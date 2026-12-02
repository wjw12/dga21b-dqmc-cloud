#!/usr/bin/env python3
"""Statistics a DQMC reference needs for the registered reading, projected from a measured chunk.

  project_cost.py OBS.h5 --core-hours H [--gates ../../gates.toml] [--cap 100] [--error-scale S] [--production-factor F]

OBS.h5 is a reduced or extrapolated DQMC file (dqmc_post.py) whose measurements cost H core-hours in total (all its
dtau runs). For each element the comparison gates (G1, G2 at its DQMC-chosen m, G3, G4, S1) the DQMC error must be
at most gate / (3 sqrt 2), its equal share of the noise rule sigma_ref^2 + sigma_ladder^2 <= (gate / 3)^2 (A5). The
multiplier of the statistics is (sigma / target)^2 (errors fall as 1 / sqrt(measurements); a Trotter systematic that
does not fall is reported apart). Elements above --cap are listed as out of reach rather than funded.
To project a production file from a smaller measured one: --error-scale S multiplies every statistical error first
(e.g. sqrt(W_measured / W_production) for the walker count, times the dtau-extrapolation amplification), and
--production-factor F is the cost of the production file at the measured file's measurements per walker, in units of
H: its dtau runs' L_tau and allocation against the measured run's, times the field's cost ratio (amendments A13, A15),
and times W_production / W_measured whenever S assumes that walker count. The quadrature error does not fall with
statistics, nor does the Trotter systematic: the multiplier is (S sigma_stat)^2 / (target^2 - sigma_quad^2 - trotter^2),
out of reach where those two alone exceed the target.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare  # noqa: E402
import obsfile  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("obs", type=Path)
    ap.add_argument("--core-hours", type=float, required=True)
    ap.add_argument("--gates", type=Path, default=None)
    ap.add_argument("--cap", type=float, default=100.0)
    ap.add_argument("--error-scale", type=float, default=1.0)
    ap.add_argument("--production-factor", type=float, default=1.0)
    a = ap.parse_args()
    gates = obsfile.load_gates(a.gates)
    o = obsfile.read_obs(a.obs)
    specs = compare.build_specs(gates, o["Lx"], o["Ly"], "gate")
    rows = []
    for name, sp in specs.items():
        if name == "S2_gap_ratio":
            continue
        for pt in sp["points"]:
            idxs = sp["indices"]
            if sp["quantity"] == "e_pole":  # G2: the m with the smallest relative error (registered choice)
                rel = []
                for m in idxs:
                    e = compare.element(o, "e_pole", compare.pos_of("e_pole", pt, m))
                    rel.append(e["error"] / abs(e["value"]) if np.isfinite(e["value"]) and e["value"] else np.inf)
                idxs = [idxs[int(np.argmin(rel))]]
            for m in idxs:
                e = compare.element(o, sp["quantity"], compare.pos_of(sp["quantity"], pt, m))
                gate = sp["tolerance"] * abs(e["value"]) if sp["kind"] == "relative" else sp["tolerance"]
                target = gate / (3.0 * np.sqrt(2.0))
                stat, quad = a.error_scale * e["statistical"], e["quadrature"]
                room = target ** 2 - quad ** 2 - e["trotter_systematic"] ** 2  # neither falls with statistics
                mult = stat ** 2 / room if room > 0 and np.isfinite(stat) else np.inf
                rows.append((name, pt, m, e["value"], stat, quad, e["trotter_systematic"], target, mult))
    print(f"{a.obs}: {o['Lx']} x {o['Ly']}, beta {o['beta']}, {a.core_hours:.1f} core-hours measured; "
          f"error scale {a.error_scale:g}, production factor {a.production_factor:g}")
    base = a.core_hours * a.production_factor
    print("gate                  q        m   value        stat err    quad err   trotter sys  target      multiplier")
    for name, pt, m, v, s, qd, t, tg, mu in rows:
        flag = "" if mu <= a.cap else "  out of reach"
        tflag = "  Trotter sys above target" if t > tg else ""
        print(f"{name:20s} {str(pt):8s} {str(m):4s} {v:11.5g} {s:11.3g} {qd:11.3g} {t:11.3g} {tg:11.3g} {mu:11.3g}{flag}{tflag}")
    reach = [r for r in rows if r[8] <= a.cap]
    by_gate = {}
    for r in reach:
        by_gate[r[0]] = max(by_gate.get(r[0], 0.0), r[8])
    for g, mu in by_gate.items():
        print(f"{g}: statistics x {mu:.3g} -> {base * max(mu, 1.0):.1f} core-hours for this file")
    if reach:
        mu = max(r[8] for r in reach)
        print(f"all reachable elements: x {mu:.3g} -> {base * max(mu, 1.0):.1f} core-hours; "
              f"{len(rows) - len(reach)} of {len(rows)} elements out of reach (multiplier > {a.cap:g})")


if __name__ == "__main__":
    main()
