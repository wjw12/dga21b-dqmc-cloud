#!/usr/bin/env python3
"""Print per-step values for the deciding elements in a saved V1 comparison."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import compare
import obsfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("comparison", type=Path)
parser.add_argument("reductions", nargs="+", type=Path)
args = parser.parse_args()
result = json.loads(args.comparison.read_text())
assert result["mode"] == "v1"
specs = compare.build_specs(obsfile.load_gates(), *result["lattice"], mode="v1")
writer = csv.writer(sys.stdout)
writer.writerow(["gate", "qx_index", "qy_index", "frequency_index", "L_tau", "dtau",
                 "value", "error", "ed", "extrapolated", "extrapolated_error", "outcome"])
for path in args.reductions:
    obs = obsfile.read_obs(path)
    assert [obs["Lx"], obs["Ly"]] == result["lattice"] and obs["beta"] == result["beta"]
    for gate in result["gates"]:
        if not gate["decides"]:
            continue
        quantity = specs[gate["name"]]["quantity"]
        for row in gate["elements"]:
            if row["gated"]:
                pos = compare.pos_of(quantity, row["q"], row["index"])
                step = compare.element(obs, quantity, pos)
                writer.writerow([gate["name"], *(row["q"] or ["", ""]), row["index"],
                                 obs["info"]["L_tau"], obs["info"]["dtau"], step["value"],
                                 step["error"], row["ref"], row["test"], row["test_error"], row["outcome"]])
