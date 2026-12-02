#!/usr/bin/env python3
"""Code checks of thermal_ed.py (exact limits and an independent code; not the unit's gates).

  check_ed.py [--sizes 2x2,4x2] [--u 9.9] [--cache DIR]

1. U = 0: chi_m(q, i Omega_m) and G(k, i nu_n) against the free bubble and 1 / (i nu - eps_k + mu): the 2 x 2 torus at
   half filling and off it (every state populated), and the 4 x 2 torus in the dilute limit (mu below the band, which
   keeps the populated sectors small while every sector serves as an intermediate state).
2. Ground state at U: the lowest eigenvalue of the half-filled sector, and the thermal energy at large beta, against
   solvers/cluster-ed ed3.hubbard (momentum-sector code, shares no code with thermal_ed.py).
3. Lehmann sum rules at U and beta: spectral norm 1, first moment eps_k - mu + U <n_dn>, and
   (1/N) sum_q S_zz(q) = (n - 2 D) / 4.
4. The remaining items of the registered V0 list at U and beta: chi_zz = chi_xx (S^+ matrix elements between other
   sectors), C(q, tau = 0) = S(q) (and S(q) as the expectation of a diagonal operator, without intermediate states),
   chi(q = 0, i Omega_m != 0) = 0, discarded Boltzmann weight; and G(k, beta/2) at U = 0.
Tolerances: [ed] V0_machine and V0_thermal_weight_discarded of the gates file (--tol overrides the first).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[3] / "solvers" / "cluster-ed"))
import obsfile
import thermal_ed as T


def free(lx, ly, beta, mu, nbos=4, nfer=8):
    eps = obsfile.eps_k(lx, ly) - mu
    f = 1 / (np.exp(beta * eps) + 1)
    chi0 = np.zeros((lx, ly, nbos))
    for qx in range(lx):
        for qy in range(ly):
            e2, f2 = np.roll(eps, (-qx, -qy), (0, 1)), np.roll(f, (-qx, -qy), (0, 1))
            d = e2 - eps
            for m in range(nbos):
                om = 2 * np.pi * m / beta
                with np.errstate(divide="ignore", invalid="ignore"):
                    term = np.where(np.abs(d) > 1e-12, (f - f2) * d / (d**2 + om**2), beta * f * (1 - f) * (m == 0))
                chi0[qx, qy, m] = term.sum() / (lx * ly)
    nu = (2 * np.arange(nfer) + 1) * np.pi / beta
    return chi0, 1 / (1j * nu[None, None] - eps[:, :, None])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="2x2,4x2")
    ap.add_argument("--u", type=float, default=9.9)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--betas", default="9.64,19.28")
    ap.add_argument("--tol", type=float, default=None)
    a = ap.parse_args()
    gates = obsfile.load_gates() or {}
    tol = a.tol if a.tol is not None else gates["ed"]["V0_machine"]
    wtol = gates.get("ed", {}).get("V0_thermal_weight_discarded", 1e-10)
    betas = [float(x) for x in a.betas.split(",")]
    sizes = [tuple(int(x) for x in s.split("x")) for s in a.sizes.split(",")]
    ok = True
    quiet = lambda *x: None
    cases = [(2, 2, 3.0, 0.0), (2, 2, 3.0, 0.7)] + ([(4, 2, 3.0, -8.0)] if (4, 2) in sizes else [])
    for lx, ly, beta, mu in cases:
        # weight cut 1e-24: at mu = -8 the susceptibility is 2e-6, so the default cut of 1e-14 would show at 5e-10 of it
        data, info = T.run(lx, ly, 0.0, beta, mu=mu, wcut=1e-24, log=quiet, cache=a.cache)
        chi0, g0 = free(lx, ly, beta, mu)
        dchi = np.abs(data["chi_m"] - chi0).max() / np.abs(chi0).max()
        dg = np.abs(data["g"] / g0 - 1).max()
        dh = np.abs(data["g_half"] - 0.5 / np.cosh(0.5 * beta * (obsfile.eps_k(lx, ly) - mu))).max() if mu == 0.0 else 0.0
        good = dchi < tol and dg < tol and dh < tol
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} U=0 {lx}x{ly} beta={beta} mu={mu}: chi_m max dev / max chi {dchi:.2e}, G max rel dev {dg:.2e}, "
              f"G(k, beta/2) max dev {dh:.2e}, dropped weight {info['dropped_weight']:.1e}")
    import ed3
    import kron
    for lx, ly in sizes:
        ed = T.ThermalED(lx, ly, a.u, log=quiet, cache=a.cache)
        n = lx * ly
        e_sector = ed.ev[n // 2, n // 2][0] + ed.mu * n  # H without the -mu N term
        tt = ((lx, 0), (0, ly))
        lat = ed3.hubbard(tt, 1.0, 0.0, 0.0, a.u)
        e3 = min(ed3.dense(s)[0] for s in (ed3.Sector(lat, n // 2, n // 2, k) for k in kron.cluster(*tt)[1]) if s.dim)
        hk = kron.hubbard_one_body(tt[0], tt[1], 1.0, 0.0, 0.0, a.u, (0.0, 0.0))[0]
        ek = float(kron.lowest(hk, hk, a.u, None, n // 2, n // 2, k=1)[0])
        st = ed.static(200.0)
        e_thermal = st["energy_per_site"] * n
        good = abs(e_sector - e3) < tol and abs(e_sector - ek) < tol and abs(e_thermal - e3) < 1e-8 and abs(st["density"] - 1) < tol
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} ground state {lx}x{ly} U={a.u}: thermal ED sector {e_sector:.12f}, ed3 {e3:.12f} "
              f"(diff {e_sector - e3:.1e}), kron.lowest {ek:.12f} (diff {e_sector - ek:.1e}); <H> at beta=200 diff {e_thermal - e3:.1e}, n - 1 = {st['density'] - 1:.1e}")
        for beta in betas:
            data, info = T.run(lx, ly, a.u, beta, log=quiet, cache=a.cache)
            sr = info["sum_rules"]
            good = all(abs(v) < tol for v in sr.values())
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} sum rules {lx}x{ly} U={a.u} beta={beta}: " + ", ".join(f"{k} {v:.1e}" for k, v in sr.items()))
            chi_zz = 0.5 * data["chi_m"]
            scale = np.abs(chi_zz).max()
            d_xx = np.abs(ed.chi_spin_xx(beta) - chi_zz).max() / scale
            c0 = ed.chi_spin(beta, 1, taus=np.array([0.0]))
            d_s0 = np.abs(c0["c_zz_tau"][:, :, 0] - c0["s_zz"]).max()
            d_sd = np.abs(ed.s_zz_direct(beta) - c0["s_zz"]).max()
            d_q0 = np.abs(chi_zz[0, 0, 1:]).max()
            dw = info["dropped_weight"]
            good = d_xx < tol and d_s0 < tol and d_sd < tol and d_q0 < tol and dw <= wtol
            ok &= good
            print(f"{'PASS' if good else 'FAIL'} V0 {lx}x{ly} U={a.u} beta={beta}: |chi_xx - chi_zz| / max chi {d_xx:.1e}, |C(q, 0) - S(q)| {d_s0:.1e}, "
                  f"|S(q) direct - S(q)| {d_sd:.1e}, |chi(q = 0, m > 0)| {d_q0:.1e}, discarded weight {dw:.1e} (tolerance {tol:g}, weight {wtol:g})")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
