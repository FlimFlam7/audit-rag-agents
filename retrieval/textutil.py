"""Small pure helpers shared by ingest and retrieval (no heavy imports)."""
import re

TOKENIZER_VERSION = "v2"
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens with punctuation stripped, keeping hyphenated ids
    such as 'sop-014' intact. Used for BOTH the BM25 index and the query so
    'strap.' and 'strap' match (plain .split() did not)."""
    return _TOKEN_RE.findall(text.lower())


def revision_key(rev: str) -> tuple:
    """Sort key for document revisions. Numeric (2 < 10), then letters in
    spreadsheet order (A < B < Z < AA), then anything else naturally.
    'UNKNOWN' sorts lowest."""
    r = (rev or "").strip().upper()
    if not r or r == "UNKNOWN":
        return (-1,)
    if r.isdigit():
        return (0, int(r))
    if r.isalpha():
        return (1, len(r), r)
    return (2, tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", r) if p))
