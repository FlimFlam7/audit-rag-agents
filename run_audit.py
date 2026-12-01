"""
End-to-end CLI.

Usage:
  # One-time (or whenever SOPs change): build/rebuild the index
  python run_audit.py ingest

  # Optional: run the retrieval service yourself (otherwise `audit` starts it)
  python run_audit.py serve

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
from config import REPORTS_DIR, SOP_SOURCE_DIR
from ingest.build_index import build_index
from inference.generate_report import generate_report
from retrieval.client import ensure_service
from validation.citation_check import validate_report


def cmd_ingest(args):
    n = build_index(source_dir=Path(args.source_dir))
    print(f"Done. {n} chunks indexed.")


def cmd_audit(args):
    notes_path = Path(args.notes_file)
    raw_notes = notes_path.read_text()

    # Retrieval is its own HTTP service. Start it if it isn't already running
    # (it is stopped again when this process exits).
    ensure_service()

    findings = generate_report(raw_notes)
    validated = validate_report(findings)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source_notes_file": str(notes_path),
        "status": "AWAITING_HUMAN_REVIEW",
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
    out_path.write_text(json.dumps(report, indent=2))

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
    p_audit.set_defaults(func=cmd_audit)

    p_serve = sub.add_parser("serve", help="Run the retrieval service in the foreground")
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
