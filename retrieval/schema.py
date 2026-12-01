"""Wire format shared by the retrieval service and its callers.

Kept free of heavy imports (chromadb, sentence-transformers) so the agent
process can use it without loading the embedding stack.
"""
from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    revision: str
    title: str
    section: str
    text: str
    score: float


_REQUIRED = {
    "chunk_id": str, "doc_id": str, "revision": str, "title": str,
    "section": str, "text": str,
}


def chunk_from_wire(d) -> RetrievedChunk:
    """Validates one chunk dict from the service. Raises ValueError on any
    contract violation so callers treat it as a permanent (non-retriable) error."""
    if not isinstance(d, dict):
        raise ValueError(f"chunk is not an object: {type(d).__name__}")
    for key, typ in _REQUIRED.items():
        if not isinstance(d.get(key), typ):
            raise ValueError(f"chunk field {key!r} missing or not {typ.__name__}")
    score = d.get("score", 0.0)
    if not isinstance(score, (int, float)):
        raise ValueError("chunk field 'score' is not a number")
    return RetrievedChunk(**{k: d[k] for k in _REQUIRED}, score=float(score))
