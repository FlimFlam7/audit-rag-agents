"""
Stage 1c: Embedding generation + vector database.

Runs locally (CPU is fine — all-MiniLM-L6-v2 is ~90MB and does not need your
laptop's 4GB of VRAM). This is deliberately NOT sent to the RTX 3060 — the
remote box is reserved for LLM inference, not embeddings.

Also builds a parallel BM25 keyword index. Your roadmap lists "add keyword
search alongside the embedding search" as an optimization step; it's included
here from the start because pure semantic search is exactly what causes
Failure 1 (auditor phrasing doesn't match SOP wording) — BM25 catches exact
term/acronym matches that embeddings sometimes blur together.
"""
import pickle
import sys
from pathlib import Path

import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import CHROMA_DB_DIR, BM25_INDEX_PATH, EMBEDDING_MODEL, SOP_SOURCE_DIR
from ingest.parse_documents import parse_directory
from ingest.chunk import chunk_documents, Chunk
from ingest.manifest import write_manifest
from retrieval.textutil import tokenize, TOKENIZER_VERSION

COLLECTION_NAME = "audit_sops"


def get_chroma_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )


def build_index(source_dir: Path = SOP_SOURCE_DIR, reset: bool = True) -> int:
    docs = parse_directory(source_dir)
    if not docs:
        print(f"[build_index] No parseable documents found in {source_dir}. "
              f"Put SOPs/TMs there first (start with a handful, not all 300).")
        return 0

    chunks = chunk_documents(docs)
    print(f"[build_index] {len(docs)} documents -> {len(chunks)} chunks")

    collection = get_chroma_collection()
    if reset:
        # Chroma has no in-place "clear"; delete and recreate for a clean rebuild.
        client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
        collection = get_chroma_collection()

    ids = [c.chunk_id for c in chunks]
    texts = [c.text for c in chunks]
    metadatas = [{
        "doc_id": c.doc_id,
        "revision": c.revision,
        "title": c.title,
        "section": c.section,
        "doc_type": c.doc_type,
        "source_path": c.source_path,
    } for c in chunks]

    # Chroma recommends batching adds for large corpora.
    BATCH = 128
    for i in range(0, len(chunks), BATCH):
        collection.add(
            ids=ids[i:i + BATCH],
            documents=texts[i:i + BATCH],
            metadatas=metadatas[i:i + BATCH],
        )

    _build_bm25_index(chunks)
    n_files = write_manifest(source_dir)
    print(f"[build_index] Wrote integrity manifest for {n_files} source files.")
    print(f"[build_index] Indexed {len(chunks)} chunks into '{COLLECTION_NAME}' "
          f"and rebuilt the BM25 keyword index.")
    return len(chunks)


def _build_bm25_index(chunks: list[Chunk]):
    tokenized = [tokenize(c.text) for c in chunks]
    bm25 = BM25Okapi(tokenized)
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump({
            "tokenizer": TOKENIZER_VERSION,
            "bm25": bm25,
            "chunk_ids": [c.chunk_id for c in chunks],
            "texts": [c.text for c in chunks],
            "metadatas": [{
                "doc_id": c.doc_id, "revision": c.revision, "title": c.title,
                "section": c.section, "doc_type": c.doc_type,
                "source_path": c.source_path,
            } for c in chunks],
        }, f)


if __name__ == "__main__":
    build_index()
