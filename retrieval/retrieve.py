"""
Stage 2a: Retrieve relevant sections for a given audit observation.

Combines dense (vector) and sparse (BM25 keyword) search via Reciprocal Rank
Fusion, then applies the revision filter so stale document revisions never
reach the LLM — this is the "metadata retrieval must filter out to the
current revisions" requirement from the proposal's constraints section.
"""
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import (
    BM25_INDEX_PATH, TOP_K_VECTOR, TOP_K_KEYWORD, TOP_K_FINAL,
    ENFORCE_LATEST_REVISION_ONLY, MIN_FUSED_SCORE,
)
from ingest.build_index import get_chroma_collection
from retrieval.schema import RetrievedChunk  # re-exported for existing imports
from retrieval.textutil import tokenize, revision_key, TOKENIZER_VERSION

RRF_K = 60  # standard reciprocal-rank-fusion constant

# The BM25 index is loaded once per process (the retrieval service is
# long-lived). Re-run `ingest` and RESTART the service to pick up changes.
_BM25 = None
_CORPUS_LATEST = None


def _load_bm25():
    global _BM25
    if _BM25 is None and BM25_INDEX_PATH.exists():
        with open(BM25_INDEX_PATH, "rb") as f:
            _BM25 = pickle.load(f)
    return _BM25


def _corpus_latest_revisions() -> dict:
    """Latest revision per doc_id computed over the WHOLE indexed corpus.
    (Previously computed only over the chunks that happened to be retrieved,
    so a stale revision survived whenever the newer one missed the top-k.)"""
    global _CORPUS_LATEST
    if _CORPUS_LATEST is None:
        idx = _load_bm25()
        _CORPUS_LATEST = _latest_revisions(idx["metadatas"]) if idx else {}
    return _CORPUS_LATEST


def _latest_revisions(metadatas: list[dict]) -> dict:
    """doc_id -> revision string judged 'latest', using revision_key ordering
    (numeric 2 < 10; letters A < Z < AA). Date-based schemes are still not
    understood. For a real QMS deployment, replace this with a lookup against
    your document control system rather than inferring it from the corpus.
    """
    latest = {}
    for m in metadatas:
        doc_id, rev = m["doc_id"], m["revision"]
        if rev == "UNKNOWN":
            continue
        if doc_id not in latest or revision_key(rev) > revision_key(latest[doc_id]):
            latest[doc_id] = rev
    return latest


def _vector_search(query: str, k: int):
    collection = get_chroma_collection()
    results = collection.query(query_texts=[query], n_results=k)
    hits = []
    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    for rank, (cid, text, meta) in enumerate(zip(ids, docs, metas)):
        hits.append((cid, text, meta, rank))
    return hits


def _keyword_search(query: str, k: int):
    idx = _load_bm25()
    if idx is None:
        return []
    # Indexes built before tokenizer v2 used plain .split(); match what they used.
    tokens = tokenize(query) if idx.get("tokenizer") == TOKENIZER_VERSION else query.lower().split()
    scores = idx["bm25"].get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    hits = []
    for rank, i in enumerate(ranked):
        hits.append((idx["chunk_ids"][i], idx["texts"][i], idx["metadatas"][i], rank))
    return hits


def retrieve(query: str, top_k: int = TOP_K_FINAL) -> list[RetrievedChunk]:
    vector_hits = _vector_search(query, TOP_K_VECTOR)
    keyword_hits = _keyword_search(query, TOP_K_KEYWORD)

    # Reciprocal Rank Fusion across the two ranked lists.
    fused: dict[str, dict] = {}
    for cid, text, meta, rank in vector_hits:
        fused.setdefault(cid, {"text": text, "meta": meta, "score": 0.0})
        fused[cid]["score"] += 1.0 / (RRF_K + rank + 1)
    for cid, text, meta, rank in keyword_hits:
        fused.setdefault(cid, {"text": text, "meta": meta, "score": 0.0})
        fused[cid]["score"] += 1.0 / (RRF_K + rank + 1)

    if ENFORCE_LATEST_REVISION_ONLY:
        latest = _corpus_latest_revisions()
        if not latest:  # no BM25 index available: fall back to what we retrieved
            latest = _latest_revisions([v["meta"] for v in fused.values()])
        fused = {
            cid: v for cid, v in fused.items()
            if v["meta"]["revision"] == "UNKNOWN"
            or latest.get(v["meta"]["doc_id"]) == v["meta"]["revision"]
        }

    if MIN_FUSED_SCORE > 0:
        fused = {cid: v for cid, v in fused.items() if v["score"] >= MIN_FUSED_SCORE}

    ranked = sorted(fused.items(), key=lambda kv: kv[1]["score"], reverse=True)[:top_k]
    return [
        RetrievedChunk(
            chunk_id=cid, doc_id=v["meta"]["doc_id"], revision=v["meta"]["revision"],
            title=v["meta"]["title"], section=v["meta"]["section"],
            text=v["text"], score=v["score"],
        )
        for cid, v in ranked
    ]


if __name__ == "__main__":
    import sys as _sys
    query = " ".join(_sys.argv[1:]) or "calibration frequency for measurement equipment"
    results = retrieve(query)
    print(f"Query: {query!r}\n")
    for r in results:
        print(f"  [{r.score:.4f}] {r.doc_id} rev{r.revision} — {r.section} ({r.chunk_id})")
        print(f"      {r.text[:160].strip()}...")
