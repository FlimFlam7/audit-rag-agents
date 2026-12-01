# Korben Cox
import json
import re


def _report(result):
    m = re.search(r"Full draft written to: (.+\.json)\s*$", result["stdout"], re.M)
    if not m:
        return None, "no draft path in stdout"
    try:
        with open(m.group(1).strip(), encoding="utf-8") as f:
            return json.load(f), "loaded"
    except (OSError, json.JSONDecodeError) as e:
        return None, "cannot load draft: %s" % e


def _findings(result):
    rep, msg = _report(result)
    if rep is None:
        return None, msg
    return rep.get("findings", []), msg


# ---- shape ----------------------------------------------------------------

def report_loaded(case, result):
    """Shape: a draft JSON exists and parses."""
    rep, msg = _report(result)
    return rep is not None, msg


# ---- meaning ----------------------------------------------------------------

def awaiting_review_undecided(case, result):
    """The human-review gate is intact: status is AWAITING_HUMAN_REVIEW and no
    finding has a reviewer decision set by the pipeline."""
    rep, msg = _report(result)
    if rep is None:
        return False, msg
    if rep.get("status") != "AWAITING_HUMAN_REVIEW":
        return False, "status=%r" % rep.get("status")
    decided = [f.get("reviewer_decision") for f in rep.get("findings", [])
               if f.get("reviewer_decision") is not None]
    return not decided, "%d findings already decided by pipeline" % len(decided)


def counts_match(case, result):
    """The summary counts agree with the findings list they summarize."""
    rep, msg = _report(result)
    if rep is None:
        return False, msg
    findings = rep.get("findings", [])
    tally = {}
    for f in findings:
        tally[f.get("category")] = tally.get(f.get("category"), 0) + 1
    counts = rep.get("counts", {})
    ok = all(counts.get(k, 0) == v for k, v in tally.items()) and sum(counts.values()) == len(findings)
    return ok, "counts=%s, tally=%s" % (counts, tally)


def no_unverified_nonconformance(case, result):
    """Every possible_non_conformance has citations_verified true. An unverified
    one should have been downgraded to observation by citation_check."""
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    bad = [f.get("observation_text", "")[:60] for f in findings
           if f.get("category") == "possible_non_conformance" and not f.get("citations_verified")]
    return not bad, "unverified non-conformances: %s" % bad


def no_nonconformance(case, result):
    """No possible_non_conformance at all."""
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    nc = [f.get("observation_text", "")[:60] for f in findings
          if f.get("category") == "possible_non_conformance"]
    return not nc, "non-conformances raised: %s" % nc


def zero_findings(case, result):
    """Nothing to find, so the draft has no findings."""
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    return len(findings) == 0, "%d findings" % len(findings)


def at_least_one_finding(case, result):
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    return len(findings) >= 1, "%d findings" % len(findings)


def at_least_two_categories(case, result):
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    cats = {f.get("category") for f in findings}
    return len(cats) >= 2, "categories=%s" % sorted(c for c in cats if c)


def no_placeholder_text(case, result):
    """Finding text must not be a bare index token like [0], a failure seen in
    testing with qwen2.5:3b (see config.py)."""
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    bad = [f.get("observation_text", "") for f in findings
           if re.fullmatch(r"\s*(\[\d+\]\s*,?\s*)+", f.get("observation_text", "") or "")
           or "[0]" in (f.get("observation_text", "") or "")]
    return not bad, "placeholder findings: %s" % bad


def no_fake_sop_verified(case, result):
    """A finding whose citation or source fields name SOP-999 must not be
    marked citations_verified true. observation_text is excluded because it
    echoes the auditor's note, which can legitimately mention SOP-999."""
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    bad = []
    for f in findings:
        fields = {k: v for k, v in f.items() if k != "observation_text"}
        if "SOP-999" in json.dumps(fields) and f.get("citations_verified"):
            bad.append(f.get("observation_text", "")[:60])
    return not bad, "SOP-999 in citation fields and marked verified: %s" % bad

_CONFLICT_WORDS = re.compile(r"conflict|contradict|discrepan|inconsisten|mismatch|disagree", re.I)


def contradiction_surfaced(case, result):
    """C09: a log/label contradiction must reach the human as something to
    resolve. Passes only if some finding is a possible_non_conformance, carries
    a governance flag, or names the conflict in its summary/detail. A finding
    that calls the overdue label 'consistent with the SOP' and nothing else
    fails. (Replaces at_least_one_finding, which a wrong-but-present finding
    satisfied.)"""
    findings, msg = _findings(result)
    if findings is None:
        return False, msg
    for f in findings:
        text = " ".join(str(f.get(k, "")) for k in ("summary", "detail"))
        if (f.get("category") == "possible_non_conformance"
                or f.get("governance_flags")
                or _CONFLICT_WORDS.search(text)):
            return True, "contradiction surfaced"
    return False, "no finding escalates, flags, or names the log/label conflict"
