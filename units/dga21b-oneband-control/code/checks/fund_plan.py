"""Funding plan for a production DQMC file from a measured single-dtau file: per gate element, the cost to reach
the equal-share target gate / (3 sqrt 2) and gate / 3, and what given budgets reach.

  fund_plan.py OBS.h5 H F S [BUDGET ...]   (H, F, S as project_cost.py --core-hours, --production-factor, --error-scale)
"""
import sys, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import compare, obsfile
path, H, F, S = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
budgets = [float(x) for x in sys.argv[5:]] or [190.0]
g = obsfile.load_gates(); o = obsfile.read_obs(path)
specs = compare.build_specs(g, o["Lx"], o["Ly"], "gate")
base = H * F
rows = []
for name, sp in specs.items():
    if name == "S2_gap_ratio": continue
    for pt in sp["points"]:
        idxs = sp["indices"]
        if sp["quantity"] == "e_pole":
            rel = [compare.element(o, "e_pole", compare.pos_of("e_pole", pt, m)) for m in idxs]
            rel = [e["error"] / abs(e["value"]) if np.isfinite(e["value"]) and e["value"] else np.inf for e in rel]
            idxs = [idxs[int(np.argmin(rel))]]
        for m in idxs:
            e = compare.element(o, sp["quantity"], compare.pos_of(sp["quantity"], pt, m))
            gate = sp["tolerance"] * abs(e["value"]) if sp["kind"] == "relative" else sp["tolerance"]
            tg = gate / (3 * np.sqrt(2)); stat = S * e["statistical"]
            room = tg ** 2 - e["quadrature"] ** 2 - e["trotter_systematic"] ** 2
            mult = stat ** 2 / room if room > 0 else np.inf
            # multiplier if the DQMC took the whole (gate/3)^2 (ladder error negligible)
            room1 = (gate / 3) ** 2 - e["quadrature"] ** 2 - e["trotter_systematic"] ** 2
            mult1 = stat ** 2 / room1 if room1 > 0 else np.inf
            rows.append((name, tuple(pt) if pt is not None else None, m, e["value"], stat / abs(e["value"]) * 100 if e["value"] else np.nan,
                         e["quadrature"] / tg if tg else np.nan, mult, mult1))
print(f"{path}: base (starting allocation) {base:.1f} core-hours (H {H:.2f} x F {F:g}), error scale {S:g}")
print("gate                 q          m  value      rel stat%  quad/target  mult(equal share)  cost   mult(whole gate/3)  cost")
for r in sorted(rows, key=lambda r: r[6]):
    print(f"{r[0]:20s} {str(r[1]):10s} {str(r[2]):2s} {r[3]:10.4g} {r[4]:8.3f}   {r[5]:8.3f}   {r[6]:10.3g} {base*max(r[6],1):8.1f}   {r[7]:10.3g} {base*max(r[7],1):8.1f}")
for B in budgets:
    mu = B / base
    ok = [r for r in rows if r[6] <= mu]; ok1 = [r for r in rows if r[7] <= mu]
    print(f"budget {B:.0f} core-hours -> statistics x {mu:.2f}: {len(ok)} of {len(rows)} elements reach the equal-share target; "
          f"{len(ok1)} reach gate/3 if the ladder error is negligible")
    print("  not reached (equal share):", [(r[0], r[1], r[2]) for r in rows if r[6] > mu])
