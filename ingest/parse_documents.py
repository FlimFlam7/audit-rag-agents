# Document Ingestion 01
# Break up PDF, Word, ane Excl files into plain text with metadata.
# Naming convention: SOP or TM followed by X.X.X.X and name of document.

import re
from dataclasses import dataclass, field
from pathlib import Path
from pypdf import PdfReader
from docx import Document as DocxDocument
import openpyxl

# "Rev" must be its own token (start of name or after _ - or space), followed by a
# short revision label (1-2 letters or 1-3 digits) that ends the token. The old
# pattern matched "rev" anywhere, so "Preventive" parsed as revision "ENTIVE".
REVISION_PATTERN = re.compile(
    r"(?:^|[_\-\s])rev[\s_\-]?([A-Za-z]{1,2}|\d{1,3})(?=$|[_\-\s.])", re.IGNORECASE
)
DOC_ID_PATTERN = re.compile(r"^(SOP|TM|WI|FORM)[-_]?(\d+)", re.IGNORECASE)

@dataclass
class ParsedDocument:
    doc_id: str            # e.g. "SOP-014"
    revision: str          # e.g. "C"  — "UNKNOWN" if it couldn't be determined
    title: str
    source_path: str
    text: str
    doc_type: str = "SOP"  # SOP, TM, WI, FORM
    warnings: list = field(default_factory=list)


def _infer_doc_id_and_revision(filename: str) -> tuple[str, str, str]:
    """Best-effort extraction of a document id and revision from a filename.
    Returns (doc_id, doc_type, revision)."""
    stem = Path(filename).stem
    doc_id_match = DOC_ID_PATTERN.match(stem)
    doc_type, doc_num = ("SOP", None)
    if doc_id_match:
        doc_type = doc_id_match.group(1).upper()
        doc_num = doc_id_match.group(2)
    doc_id = f"{doc_type}-{doc_num}" if doc_num else stem

    rev_matches = REVISION_PATTERN.findall(stem)  # take the LAST match: "..._Review_Rev-B" -> B
    revision = rev_matches[-1].upper() if rev_matches else "UNKNOWN"
    return doc_id, doc_type, revision


def parse_pdf(path: Path) -> ParsedDocument:
    reader = PdfReader(str(path))
    text_parts = []
    for page in reader.pages:
        text_parts.append(page.extract_text() or "")
    text = "\n".join(text_parts)
    doc_id, doc_type, revision = _infer_doc_id_and_revision(path.name)
    warnings = []
    if revision == "UNKNOWN":
        warnings.append(f"Could not determine revision from filename: {path.name}")
    return ParsedDocument(
        doc_id=doc_id, revision=revision, title=path.stem,
        source_path=str(path), text=text, doc_type=doc_type, warnings=warnings,
    )


def parse_docx(path: Path) -> ParsedDocument:
    doc = DocxDocument(str(path))
    parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            # Preserve heading level as a lightweight markdown marker so the
            # chunker can split on section boundaries later.
            if para.style and para.style.name and para.style.name.startswith("Heading"):
                level = "".join(c for c in para.style.name if c.isdigit()) or "1"
                parts.append(f"\n{'#' * int(level)} {para.text.strip()}\n")
            else:
                parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    doc_id, doc_type, revision = _infer_doc_id_and_revision(path.name)
    warnings = []
    if revision == "UNKNOWN":
        warnings.append(f"Could not determine revision from filename: {path.name}")
    return ParsedDocument(
        doc_id=doc_id, revision=revision, title=path.stem,
        source_path=str(path), text=text, doc_type=doc_type, warnings=warnings,
    )


def parse_xlsx(path: Path) -> ParsedDocument:
    wb = openpyxl.load_workbook(str(path), data_only=True)
    parts = []
    for sheet in wb.worksheets:
        parts.append(f"\n## Sheet: {sheet.title}\n")
        for row in sheet.iter_rows(values_only=True):
            cells = [str(c) for c in row if c is not None]
            if cells:
                parts.append(" | ".join(cells))
    text = "\n".join(parts)
    doc_id, doc_type, revision = _infer_doc_id_and_revision(path.name)
    warnings = []
    if revision == "UNKNOWN":
        warnings.append(f"Could not determine revision from filename: {path.name}")
    return ParsedDocument(
        doc_id=doc_id, revision=revision, title=path.stem,
        source_path=str(path), text=text, doc_type=doc_type, warnings=warnings,
    )


PARSERS = {".pdf": parse_pdf, ".docx": parse_docx, ".xlsx": parse_xlsx}


def parse_directory(source_dir: Path) -> list[ParsedDocument]:
    """Parse every supported file under source_dir. Skips and warns on
    unsupported extensions rather than failing the whole ingestion run."""
    results = []
    skipped = []
    for path in sorted(Path(source_dir).rglob("*")):
        if not path.is_file():
            continue
        parser = PARSERS.get(path.suffix.lower())
        if parser is None:
            skipped.append(path.name)
            continue
        try:
            results.append(parser(path))
        except Exception as e:
            print(f"[parse_documents] FAILED to parse {path.name}: {e}")
    if skipped:
        print(f"[parse_documents] Skipped {len(skipped)} unsupported files: {skipped[:10]}"
              f"{'...' if len(skipped) > 10 else ''}")
    unknown_revisions = [d for d in results if d.revision == "UNKNOWN"]
    if unknown_revisions:
        print(f"[parse_documents] WARNING: {len(unknown_revisions)} documents have an "
              f"unresolved revision. These will NOT be filtered correctly by "
              f"ENFORCE_LATEST_REVISION_ONLY. Fix filenames or extend "
              f"_infer_doc_id_and_revision() to match your naming convention.")
    return results


if __name__ == "__main__":  
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from config import SOP_SOURCE_DIR

    docs = parse_directory(SOP_SOURCE_DIR)
    print(f"Parsed {len(docs)} documents.")
    for d in docs[:5]:
        print(f"  {d.doc_id} rev {d.revision} — {len(d.text)} chars — {d.source_path}")
