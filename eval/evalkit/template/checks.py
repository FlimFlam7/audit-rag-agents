"""Your custom checks. Each takes (case, result) and returns (ok, message).

result keys: stdout, stderr, exit_code, latency_s, json (parsed stdout, or None).
case is the line from cases.jsonl, so you can read case["input"] or any extra
fields you add to a case (for example "expected_min_faces").

Good meaning checks from this class's Project 2 submissions:
  - a generated mesh must not be a sliver: minimum extent and face count
  - a "fixed" manifest must not still run as root
  - zero detections must produce status "no_detection", not a movement of 0.0
  - a fallback must change the reported status, not just the output
"""


def example_property_check(case, result):
    js = result["json"] or {}
    status = js.get("status")
    return status in ("not_found", "missing", "no_detection"), "status=%r" % status
