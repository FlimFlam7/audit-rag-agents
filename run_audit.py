"""
End-to-end CLI.

Usage:
  # One-time (or whenever SOPs change): build/rebuild the index
  python run_audit.py ingest

  # Optional: run the retrieval service yourself (otherwise `audit` starts it)
  python run_audit.py serve

  # Check that the index, LLM backend and models are ready
  python run_audit.py check

  # Run an audit against a notes file, produce a report awaiting human review
  python run_audit.py audit sample_data/sample_audit_notes.txt

The output is deliberately NOT a "final audit report" — it's a draft with
every finding tagged for the human reviewer to accept/reject, per the
architecture's mandatory Human Review gate before Final Audit Report.
"""
import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from config import (REPORTS_DIR, SOP_SOURCE_DIR, BM25_INDEX_PATH, LLM_BACKEND, OLLAMA_HOST,
                    OPENWEBUI_URL, OPENWEBUI_MODEL, OPENWEBUI_VERIFIER_MODEL,
                    SEGMENTATION_MODEL, GENERATION_MODEL, VERIFIER_MODEL)
from ingest.manifest import verify_manifest
from inference.generate_report import generate_report
from retrieval.client import ensure_service
from validation.citation_check import validate_report


def cmd_ingest(args):
    from ingest.build_index import build_index  # heavy imports only when needed
    n = build_index(source_dir=Path(args.source_dir))
    print(f"Done. {n} chunks indexed.")


def _models_in_use() -> dict:
    if LLM_BACKEND == "openwebui":
        return {"backend": "openwebui", "segmenter": OPENWEBUI_MODEL,
                "generator": OPENWEBUI_MODEL, "verifier": OPENWEBUI_VERIFIER_MODEL}
    return {"backend": "ollama", "segmenter": SEGMENTATION_MODEL,
            "generator": GENERATION_MODEL, "verifier": VERIFIER_MODEL}


def cmd_check(args):
    """Preflight: report what is missing instead of failing mid-audit."""
    import requests
    ok = True

    def line(good, msg):
        nonlocal ok
        ok = ok and good
        print(("[ OK ] " if good else "[FAIL] ") + msg)

    n_sops = len([p for p in Path(SOP_SOURCE_DIR).rglob("*") if p.suffix.lower() in (".docx", ".pdf", ".xlsx")])
    line(n_sops > 0, f"{n_sops} SOP file(s) in {SOP_SOURCE_DIR}")
    line(BM25_INDEX_PATH.exists(), "index built" if BM25_INDEX_PATH.exists()
         else "index missing: run `python run_audit.py ingest`")
    if BM25_INDEX_PATH.exists():
        problems = verify_manifest(Path(SOP_SOURCE_DIR))
        line(not problems, "SOPs match the index" if not problems else "; ".join(problems[:3]))
    models = _models_in_use()
    print(f"       backend={models['backend']} segmenter={models['segmenter']} "
          f"generator={models['generator']} verifier={models['verifier']}")
    try:
        if LLM_BACKEND == "openwebui":
            from config import OPENWEBUI_API_KEY
            if not (OPENWEBUI_URL and OPENWEBUI_API_KEY and OPENWEBUI_MODEL):
                line(False, "Open WebUI selected but OPENWEBUI_URL / OPENWEBUI_API_KEY / OPENWEBUI_MODEL not all set")
            else:
                r = requests.get(f"{OPENWEBUI_URL}/api/models",
                                 headers={"Authorization": f"Bearer {OPENWEBUI_API_KEY}"}, timeout=10)
                ids = {m.get("id") for m in r.json().get("data", [])} if r.ok else set()
                line(r.ok, f"Open WebUI reachable (HTTP {r.status_code})")
                for m in {OPENWEBUI_MODEL, OPENWEBUI_VERIFIER_MODEL}:
                    line(m in ids, f"model '{m}' " + ("is listed" if m in ids else "NOT listed by /api/models"))
        else:
            r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
            have = {m["name"] for m in r.json().get("models", [])}
            line(r.ok, f"Ollama reachable at {OLLAMA_HOST}")
            for m in {SEGMENTATION_MODEL, GENERATION_MODEL, VERIFIER_MODEL}:
                line(m in have, f"model '{m}' " + ("is pulled" if m in have else f"missing: ollama pull {m}"))
    except (requests.exceptions.RequestException, ValueError, KeyError) as e:
        line(False, f"LLM backend not reachable ({type(e).__name__}). Is Ollama running / is the server up?")
    print("\nReady." if ok else "\nFix the [FAIL] items above, then run `check` again.")
    sys.exit(0 if ok else 1)


def cmd_audit(args):
    notes_path = Path(args.notes_file)
    if not notes_path.is_file():
        sys.exit(f"Notes file not found: {notes_path}\n"
                 f"Try the bundled example: python run_audit.py audit sample_data/sample_audit_notes.txt")
    raw_notes = notes_path.read_text(encoding="utf-8", errors="replace")
    if not raw_notes.strip():
        sys.exit(f"Notes file is empty: {notes_path}")
    if not BM25_INDEX_PATH.exists():
        sys.exit("No index found. Run first: python run_audit.py ingest")
    integrity = verify_manifest(Path(SOP_SOURCE_DIR))
    if integrity and not args.allow_changed_sops:
        sys.exit("SOP files differ from the indexed copy:\n  " + "\n  ".join(integrity) +
                 "\nIf the change was released by document control, re-run `python run_audit.py ingest`. "
                 "Otherwise investigate. To audit anyway: add --allow-changed-sops.")

    # Retrieval is its own HTTP service. Start it if it isn't already running
    # (it is stopped again when this process exits).
    ensure_service()

    findings = generate_report(raw_notes)
    validated = validate_report(findings)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_notes_file": str(notes_path),
        "status": "AWAITING_HUMAN_REVIEW",
        "models": _models_in_use(),
        "corpus_integrity": integrity or "ok",
        "findings": [],
    }
    counts = {"commendation": 0, "observation": 0, "possible_non_conformance": 0}
    for v in validated:
        counts[v.finding.category] = counts.get(v.finding.category, 0) + 1
        report["findings"].append({
            **asdict(v.finding),
            "governance_flags": v.flags,
            "citations_verified": v.citations_verified,
            "reviewer_decision": None,  # "accepted" | "rejected" | "edited" — filled by human
        })
    report["counts"] = counts

    out_path = REPORTS_DIR / f"draft_{notes_path.stem}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"\n=== DRAFT REPORT (human review required) ===")
    print(f"Commendations: {counts.get('commendation', 0)}  "
          f"Observations: {counts.get('observation', 0)}  "
          f"Possible non-conformances: {counts.get('possible_non_conformance', 0)}")
    flagged = [v for v in validated if v.flags]
    if flagged:
        print(f"\n{len(flagged)} finding(s) raised governance flags — check these first:")
        for v in flagged:
            print(f"  - {v.finding.observation_text[:70]}...")
            for flag in v.flags:
                print(f"      * {flag}")
    print(f"\nFull draft written to: {out_path}")


def cmd_serve(args):
    from retrieval.service import main as serve_main
    serve_main()


def main():
    parser = argparse.ArgumentParser(description="ISO internal-audit RAG pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Parse, chunk, and index SOPs/TMs")
    p_ingest.add_argument("--source-dir", default=str(SOP_SOURCE_DIR))
    p_ingest.set_defaults(func=cmd_ingest)

    p_audit = sub.add_parser("audit", help="Run the pipeline against a notes file")
    p_audit.add_argument("notes_file")
    p_audit.add_argument("--allow-changed-sops", action="store_true",
                         help="run even though SOP files differ from the indexed copy")
    p_audit.set_defaults(func=cmd_audit)

    p_check = sub.add_parser("check", help="Preflight: index, SOP integrity, LLM backend and models")
    p_check.set_defaults(func=cmd_check)

    p_serve = sub.add_parser("serve", help="Run the retrieval service in the foreground")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
