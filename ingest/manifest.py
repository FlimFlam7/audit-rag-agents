"""
Corpus integrity manifest.

At ingest we record the SHA-256 of every SOP file. Before an audit we compare
the files on disk with that record. This catches two things: SOPs edited (or
added/removed) after the index was built, so the index no longer reflects the
documents, and silent tampering that happens between ingests.

Limit: it cannot tell you whether the text was legitimate when you ingested
it. Treat re-running `ingest` as the approval step: only do it after document
control has released the change.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import MANIFEST_PATH, SOP_SOURCE_DIR

SUPPORTED = {".docx", ".pdf", ".xlsx"}


def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def snapshot(source_dir: Path) -> dict:
    source_dir = Path(source_dir)
    return {
        p.relative_to(source_dir).as_posix(): _hash_file(p)
        for p in sorted(source_dir.rglob("*"))
        if p.is_file() and p.suffix.lower() in SUPPORTED and not p.name.startswith("~$")
    }


def write_manifest(source_dir: Path = SOP_SOURCE_DIR, path: Path = MANIFEST_PATH) -> int:
    snap = snapshot(source_dir)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps({"source_dir": str(source_dir), "files": snap}, indent=2),
                          encoding="utf-8")
    return len(snap)


def verify_manifest(source_dir: Path = SOP_SOURCE_DIR, path: Path = MANIFEST_PATH) -> list[str]:
    """Returns human-readable problems; empty list means the corpus matches the
    index it was built from."""
    path = Path(path)
    if not path.exists():
        return ["No integrity manifest found (index built before manifests existed, or "
                "never built). Run: python run_audit.py ingest"]
    recorded = json.loads(path.read_text(encoding="utf-8"))["files"]
    current = snapshot(source_dir)
    problems = []
    for name in sorted(set(recorded) | set(current)):
        if name not in current:
            problems.append(f"REMOVED since ingest: {name}")
        elif name not in recorded:
            problems.append(f"ADDED since ingest: {name}")
        elif recorded[name] != current[name]:
            problems.append(f"CHANGED since ingest: {name}")
    return problems
