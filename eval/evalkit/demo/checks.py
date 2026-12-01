"""Custom checks for the demo. Each takes (case, result) and returns (ok, message).

result has: stdout, stderr, exit_code, latency_s, json (parsed stdout or None).
"""


def plausible_air_temp(case, result):
    """A property check: no reference answer needed, just physics.

    Catches the Kelvin case. Does not catch the Fahrenheit case, because 70.7 is
    inside the sensor's rated range of -80 to 85 C. Property checks catch some
    wrong answers, reference checks catch others; you usually need both.
    """
    js = result["json"] or {}
    v = js.get("value_c")
    if not isinstance(v, (int, float)):
        return False, "value_c missing"
    return -80 <= v <= 85, "value_c=%s, rated range -80..85" % v


def zero_needs_evidence(case, result):
    """Exactly 0.0 is suspicious unless the input actually says 0."""
    js = result["json"] or {}
    if js.get("value_c") == 0.0 and js.get("status") == "ok":
        return ("=0" in case["input"] or "=-0" in case["input"]), "0.0 reported; input says %r" % case["input"]
    return True, "not a zero reading"
