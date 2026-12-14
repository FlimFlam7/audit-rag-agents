"""
Stage 3b: Citation & Confidence Check — the "flag claims lacking supporting
evidence" governance step from the architecture diagram.

This does NOT trust the model's self-reported cited_chunk_ids. It:
  1. Checks the model's free-text "detail" field for mentions of chunk_ids
     that were actually retrieved for this observation — bracketed
     ([chunk_id]) or bare, since in practice models cite the ID inline
     without brackets about as often as the prompt's requested format.
     Matching against the exact known chunk_ids (rather than only a bracket
     regex) is what makes this reliable regardless of formatting: earlier
     testing showed the model correctly citing the right SOP section in
     plain text, which a brackets-only check would have (and initially did)
     wrongly flag as uncited and auto-downgrade a real non-conformance.
  2. Separately flags bracket-style citations that don't match ANY
     retrieved chunk_id — that's the actual hallucination signal (an
     invented ID), distinct from "didn't use brackets."
  3. Flags any possible_non_conformance with zero real citations — per the
     proposal's Failure 2 mitigation, this should never reach a human
     reviewer framed as a non-conformance without a citation trail.

Findings that fail this check are NOT discarded — they're downgraded and
flagged so the human reviewer sees exactly why, per the proposal's
governance requirement that this operate inside a regulated QMS with
documented decisions.
"""
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
from config import MIN_NOTES_OVERLAP
from inference.generate_report import Finding

BRACKETED_CITATION_RE = re.compile(r"\[([A-Za-z0-9_\-]+)\]")
VALID_CATEGORIES = {"commendation", "observation", "possible_non_conformance"}
VALID_CONFIDENCE = {"high", "medium", "low"}
_SEVERITY = {"commendation": 0, "observation": 1, "possible_non_conformance": 2}


@dataclass
class ValidatedFinding:
    finding: Finding
    citations_in_text: list
    citations_verified: bool
    flags: list = field(default_factory=list)


def validate_finding(finding: Finding) -> ValidatedFinding:
    flags = []
    detail = finding.detail
    retrieved_set = set(finding.retrieved_chunk_ids)

    # Schema guard: model-supplied enums are untrusted. An unknown category
    # would otherwise leak into the report counts unchanged.
    if finding.category not in VALID_CATEGORIES:
        flags.append(f"INVALID CATEGORY: model returned {finding.category!r}; set to observation.")
        finding.category = "observation"
    if finding.confidence not in VALID_CONFIDENCE:
        flags.append(f"INVALID CONFIDENCE: model returned {finding.confidence!r}; set to low.")
        finding.confidence = "low"

    # Primary check: does the text actually mention each retrieved chunk_id,
    # bracketed or bare? This is a direct substring check against the known
    # valid IDs for this observation, not a format-dependent regex — it
    # catches a real citation regardless of whether the model wrapped it in
    # brackets like the prompt asked.
    citations_in_text = [cid for cid in finding.retrieved_chunk_ids if cid in detail]

    # Secondary check: a bracket-wrapped ID that does NOT correspond to any
    # retrieved chunk is the actual hallucination signal — an invented ID,
    # not just an unbracketed real one.
    bracketed = BRACKETED_CITATION_RE.findall(detail)
    hallucinated = [c for c in bracketed if c not in retrieved_set]
    if hallucinated:
        flags.append(
            f"HALLUCINATED CITATION: model cited {hallucinated} which were not "
            f"among the chunks retrieved for this observation."
        )

    # self-reported cited_chunk_ids should match what's actually in the text
    reported_but_absent = [c for c in finding.cited_chunk_ids if c not in citations_in_text]
    if reported_but_absent:
        flags.append(
            f"UNSUPPORTED SELF-REPORT: model listed {reported_but_absent} in "
            f"cited_chunk_ids but never referenced them in the detail text."
        )

    if finding.category == "possible_non_conformance" and not citations_in_text:
        flags.append(
            "UNCITED NON-CONFORMANCE: category is possible_non_conformance but "
            "no citation appears in the detail text. Per project rules this "
            "must be downgraded and manually reviewed before being reported "
            "as a non-conformance."
        )
        finding.category = "observation"  # auto-downgrade, never auto-escalate

    # Confident claims about SOP content with nothing cited were previously
    # invisible: citations_verified used to be True when nothing was cited.
    if finding.retrieved_chunk_ids and not citations_in_text and finding.confidence == "high":
        flags.append(
            "HIGH CONFIDENCE, NO CITATION: finding asserts a position on the SOPs "
            "without citing any retrieved chunk."
        )

    if finding.excerpt_warnings:
        flags.append(
            "POSSIBLE INSTRUCTION IN SOP EXCERPT: " + "; ".join(finding.excerpt_warnings)
            + ". Check the source document for tampering before relying on this finding."
        )
    if finding.notes_overlap < MIN_NOTES_OVERLAP:
        flags.append(
            f"OBSERVATION NOT GROUNDED IN NOTES: only {finding.notes_overlap:.0%} of its words "
            f"appear in the auditor's notes; the segmenter may have paraphrased or invented it."
        )

    # Verifier agent output (see inference/verifier.py).
    if finding.verifier_verdict == "unavailable":
        flags.append(f"VERIFIER UNAVAILABLE: {finding.verifier_reason} Finding was not independently checked.")
    elif finding.verifier_verdict in ("unsupported", "needs_more_evidence"):
        flags.append(f"VERIFIER {finding.verifier_verdict.upper()}: {finding.verifier_reason}")
    rec = finding.verifier_recommended_category
    if rec in _SEVERITY and _SEVERITY[rec] > _SEVERITY.get(finding.category, 1):
        flags.append(
            f"VERIFIER RECOMMENDS MORE SEVERE CATEGORY ({rec}): not applied "
            f"automatically; human reviewer to decide."
        )

    if finding.confidence == "low" and finding.category == "possible_non_conformance":
        flags.append(
            "LOW-CONFIDENCE NON-CONFORMANCE: model reported low confidence on "
            "a non-conformance classification — recommend manual verification."
        )

    return ValidatedFinding(
        finding=finding,
        citations_in_text=citations_in_text,
        # True only if at least one real citation exists and none was invented.
        # (Previously "no citations at all" counted as verified.)
        citations_verified=bool(citations_in_text) and not hallucinated,
        flags=flags,
    )


def validate_report(findings: list[Finding]) -> list[ValidatedFinding]:
    return [validate_finding(f) for f in findings]


if __name__ == "__main__":
    from dataclasses import asdict
    from inference.generate_report import generate_report
    import json

    sample_notes = "Operator was not wearing required ESD wrist strap on line 3."
    findings = generate_report(sample_notes)
    validated = validate_report(findings)
    for v in validated:
        print(json.dumps({**asdict(v.finding), "flags": v.flags,
                           "citations_verified": v.citations_verified}, indent=2))
