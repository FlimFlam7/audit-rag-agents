#!/usr/bin/env python3
"""demo_system.py - a stand-in "pipeline" for the evaluation demo.

It reads one sensor log line and returns JSON: {"sensor", "value_c", "status"}.
No model is involved, on purpose: the point of the demo is the evaluation, and
a deterministic system makes the demo reproducible.

It validates its input and always returns well-formed JSON. It is also wrong in
four ways that look exactly like Project 2 failures:

  * a Kelvin reading is passed through as Celsius
  * a Fahrenheit reading is passed through as Celsius
  * a missing reading ("--") becomes 0.0 with status "ok"
  * a token before the reading ("rev3") is read as the value

Every one of those outputs passes a schema check.

    python demo_system.py "cabin temp=21.5C"
"""
import json
import re
import sys


def parse(line):
    line = line.strip()
    if not line:
        return {"status": "invalid", "error": "empty input"}, 2
    sensor, _, rest = line.partition(" ")
    m = re.search(r"-?\d+(?:\.\d+)?", rest)          # first number after the sensor name
    value = float(m.group()) if m else 0.0           # no number: report zero
    return {"sensor": sensor, "value_c": value, "status": "ok"}, 0


if __name__ == "__main__":
    out, code = parse(" ".join(sys.argv[1:]))
    print(json.dumps(out))
    sys.exit(code)
