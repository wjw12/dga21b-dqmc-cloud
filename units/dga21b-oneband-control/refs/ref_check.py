"""Apply the registered R1 (Varney 2009) and R2 (Sengupta 2002) gates to the SmoQyDQMC runs of
smoqy_hubbard.jl. Reads <dir>/hub_L*_U*_b*_dt*-<sID>/ CSV outputs; Delta-tau extrapolation linear in dtau^2
from the two dtau values; errors propagated as independent.
usage: python -I ref_check.py VARNEY_DIR SENGUPTA_DIR  (prints JSON)
"""
import glob
import json
import os
import re
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
GATES = tomllib.load(open(os.path.join(HERE, "..", "gates.toml"), "rb"))["references"]


def runs(root):
    out = {}
    for d in glob.glob(os.path.join(root, "hub_L*")):
        m = re.search(r"hub_L(\d+)_U([\d.]+)_b([\d.]+)_dt([\d.]+)-\d+$", d)
        if m and glob.glob(os.path.join(d, "global_stats*.csv")):
            out[(int(m[1]), float(m[2]), float(m[3]), float(m[4]))] = d
    return out


def table(path):
    rows = [l.split() for l in open(path)]
    return rows[0], rows[1:]


def global_stat(d, name):
    head, rows = table(glob.glob(os.path.join(d, "global_stats*.csv"))[0])
    r = [r for r in rows if r[0] == name][0]
    return float(r[1]), float(r[3])


def momentum(d, kind):
    f = glob.glob(os.path.join(d, kind, "spin_z", f"spin_z_momentum_{kind}_stats*.csv"))[0]
    head, rows = table(f)
    i2, i1, im, ie = head.index("K_2"), head.index("K_1"), head.index("MEAN_REAL"), head.index("STD")
    return {(int(r[i1]), int(r[i2])): (float(r[im]), float(r[ie])) for r in rows}


def extrap(pairs):
    """pairs: {dtau: (value, err)} with two dtau; Q0 = Q(d1) + (Q(d1) - Q(d2)) d1^2/(d2^2 - d1^2)."""
    (d1, (q1, e1)), (d2, (q2, e2)) = sorted(pairs.items())
    w = d1 ** 2 / (d2 ** 2 - d1 ** 2)
    return q1 + (q1 - q2) * w, ((1 + w) ** 2 * e1 ** 2 + w ** 2 * e2 ** 2) ** 0.5


def varney(root):
    g = GATES["R1_varney2009"]
    res = {}
    rs = runs(root)
    for U in (8.0, 12.0):
        pts = {}
        for (L, u, b, dt), d in rs.items():
            if L == 10 and u == U and b == 12.0:
                dv, de = global_stat(d, "double_occ")
                pts[dt] = (1 - 2 * dv, 2 * de)
        c0, e0 = extrap(pts)
        ref = g["values"][f"U{int(U)}"]
        res[f"U{int(U)}"] = {"C00_by_dtau": {str(k): v for k, v in pts.items()}, "C00_extrap": [c0, e0],
                             "reference": ref, "diff": c0 - ref, "tolerance": g["tolerance_abs"],
                             "pass": abs(c0 - ref) <= g["tolerance_abs"]}
    return res


def sengupta(root):
    g = GATES["R2_sengupta2002"]
    res = {}
    rs = runs(root)
    for U in (6.0, 8.0):
        pts, absw = {}, {}
        for (L, u, b, dt), d in rs.items():
            if L == 8 and u == U and b == 3.0:
                S, X = momentum(d, "equal-time"), momentum(d, "integrated")

                def w(k):
                    s, se = S[k]
                    x, xe = X[k]
                    return 2 * s / x, 2 * s / x * ((se / s) ** 2 + (xe / x) ** 2) ** 0.5

                wd, wde = w((2, 2))
                wa = [w((4, 0)), w((0, 4))]
                wz, wze = 0.5 * (wa[0][0] + wa[1][0]), 0.5 * (wa[0][1] ** 2 + wa[1][1] ** 2) ** 0.5
                r = wd / wz
                pts[dt] = (r, r * ((wde / wd) ** 2 + (wze / wz) ** 2) ** 0.5)
                absw[str(dt)] = {"w(pi,0)": [wz, wze], "w(pi/2,pi/2)": [wd, wde]}
        r0, e0 = extrap(pts)
        ref = g["values"][f"U{int(U)}"]
        res[f"U{int(U)}"] = {"ratio_by_dtau": {str(k): v for k, v in pts.items()}, "ratio_extrap": [r0, e0],
                             "w_by_dtau": absw, "reference": ref, "diff": r0 - ref,
                             "tolerance": g["tolerance_abs"], "pass": abs(r0 - ref) <= g["tolerance_abs"]}
    return res


if __name__ == "__main__":
    print(json.dumps({"R1": varney(sys.argv[1]), "R2": sengupta(sys.argv[2])}, indent=1))
