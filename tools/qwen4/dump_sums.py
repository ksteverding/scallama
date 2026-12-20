#!/usr/bin/env python3
"""Reads the output of llama.cpp's llama-eval-callback and writes, per decode, the named
tensors in order with their shape, sum and the first values shown: dump_sums.py CB_OUT > JSON."""
import json, math, re, sys

head = re.compile(r"common_debug_cb_eval:\s+(.+?) = \(f32\)\s+(\w+)\(.*\) = \{([\d, ]+)\}")
passes, current, entry = [], None, None
for line in open(sys.argv[1], errors="replace"):
    m = head.match(line)
    if m:
        name, op, shape = m.group(1).strip(), m.group(2), [int(v) for v in m.group(3).split(",")]
        entry = None
        if name == "node_0" or current is None:
            current = []
            passes.append(current)
        if not name.startswith("node_") and "(" not in name:
            entry = {"name": name, "op": op, "shape": [v for v in shape if v != 1] or [1], "first": None}
            current.append(entry)
    elif entry is not None:
        s = re.match(r"\s+sum = (\S+)", line)
        if s:
            entry["sum"] = float(s.group(1))
        elif entry["first"] is None:
            values = re.findall(r"-?\d+\.\d+", line.split("...")[0])
            if values:
                entry["first"] = [float(v) for v in values[:3]]
# A sum that is not a number (a mask of minus infinity) is nothing to compare.
finite = [[e for e in tensors if math.isfinite(e.get("sum", math.nan))] for tensors in passes]
json.dump(finite, sys.stdout, indent=0, allow_nan=False)
