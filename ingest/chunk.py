"""
Stage 1b: Chunking.

Your roadmap correctly flags "chunk by section/heading so requirements don't
get cut in half" as an optimization step — this implementation does that
from the start rather than as a later pass, since naive fixed-size chunking
is the single most common cause of Failure 1 (relevant SOP never found).

Strategy:
  1. Split on markdown-style headings (## ...) that parse_documents.py
     inserted for Word docs, or on ALL-CAPS lines / numbered section headers
     for PDFs where no heading markup survives extraction.
  2. Within an over-long section, fall back to a sliding window so no chunk
     exceeds CHUNK_SIZE_TOKENS.
  3. Never split a chunk smaller than ~40 words off on its own — merge it
     with the previous chunk instead (avoids near-empty, low-signal chunks).
"""
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS
from ingest.parse_documents import ParsedDocument

HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
# Fallback heading heuristics for PDFs with no markdown: numbered sections
# ("4.2 Calibration Requirements") or short ALL-CAPS lines.
FALLBACK_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+[A-Z][^\n]{3,80}|[A-Z][A-Z \-/&]{6,60})$", re.MULTILINE
)

MIN_CHUNK_WORDS = 40


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    revision: str
    title: str
    section: str
    doc_type: str
    source_path: str
    text: str


def _split_into_sections(text: str) -> list[tuple[str, str]]:
    """Returns list of (section_heading, section_text)."""
    matches = list(HEADING_RE.finditer(text))
    if not matches:
        matches = list(FALLBACK_HEADING_RE.finditer(text))

    if not matches:
        return [("(no heading)", text)]

    sections = []
    for i, m in enumerate(matches):
        heading = m.group(0).lstrip("#").strip()
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append((heading, body))
    # Capture any preamble before the first heading
    if matches[0].start() > 0:
        preamble = text[: matches[0].start()].strip()
        if preamble:
            sections.insert(0, ("(preamble)", preamble))
    return sections


def _sliding_window(words: list[str], size: int, overlap: int):
    step = max(size - overlap, 1)
    for start in range(0, len(words), step):
        window = words[start:start + size]
        if window:
            yield " ".join(window)
        if start + size >= len(words):
            break


def chunk_document(doc: ParsedDocument) -> list[Chunk]:
    sections = _split_into_sections(doc.text)
    chunks: list[Chunk] = []
    pending_small: str | None = None

    for sec_idx, (heading, body) in enumerate(sections):
        words = body.split()
        if len(words) <= CHUNK_SIZE_TOKENS:
            pieces = [body]
        else:
            pieces = list(_sliding_window(words, CHUNK_SIZE_TOKENS, CHUNK_OVERLAP_TOKENS))

        for piece_idx, piece in enumerate(pieces):
            if len(piece.split()) < MIN_CHUNK_WORDS and chunks:
                # merge tiny trailing piece into the previous chunk
                chunks[-1].text += "\n" + piece
                continue
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}_rev{doc.revision}_s{sec_idx}_p{piece_idx}",
                doc_id=doc.doc_id,
                revision=doc.revision,
                title=doc.title,
                section=heading,
                doc_type=doc.doc_type,
                source_path=doc.source_path,
                text=piece,
            ))
    return chunks


def chunk_documents(docs: list[ParsedDocument]) -> list[Chunk]:
    all_chunks = []
    for doc in docs:
        all_chunks.extend(chunk_document(doc))
    return all_chunks


if __name__ == "__main__":
    from config import SOP_SOURCE_DIR
    from ingest.parse_documents import parse_directory

    docs = parse_directory(SOP_SOURCE_DIR)
    chunks = chunk_documents(docs)
    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    for c in chunks[:3]:
        print(f"  [{c.chunk_id}] section='{c.section}' ({len(c.text.split())} words)")
