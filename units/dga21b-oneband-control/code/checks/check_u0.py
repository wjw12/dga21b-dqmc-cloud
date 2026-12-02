#!/usr/bin/env python3
"""Code check of dqmc_run.jl + dqmc_post.py at U = 0 (not a gate of the unit).

  check_u0.py RUN_DIR [RUN_DIR ...]      runs of dqmc_run.jl with --U 0.0 (any lattice, beta, dtau)

At U = 0 the propagator is exact for every field configuration, so the samples C(q, tau_l) and g(k, tau_l) must equal
the free functions to rounding, and chi_m(q, i Omega_m), G(k, i nu_n) and Sigma differ from the free values by the
quadrature error only, which is O(dtau^4) for the spline rule (inside the "exact up to dtau^2" requirement). Printed:
the sample deviations, the deviations of the transforms, their ratio to the reported quadrature estimate, and, for
runs of one lattice at different dtau, the observed order of convergence.
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import dqmc_post
import obsfile


def free(lx, ly, beta, mu, ltau, nbos, nfer):
    eps = obsfile.eps_k(lx, ly) - mu
    from scipy.special import expit
    f, fbar = expit(-beta * eps), expit(beta * eps)  # f and 1 - f, each without cancellation
    tau = np.linspace(0, beta, ltau + 1)
    g_tau = fbar[:, :, None] * np.exp(-eps[:, :, None] * tau)
    chi = np.zeros((lx, ly, nbos))
    c_tau = np.zeros((lx, ly, ltau + 1))
    for qx in range(lx):
        for qy in range(ly):
            e2, f2 = np.roll(eps, (-qx, -qy), (0, 1)), np.roll(f, (-qx, -qy), (0, 1))
            fbar2 = np.roll(fbar, (-qx, -qy), (0, 1))
            d = e2 - eps
            c_tau[qx, qy] = 0.5 * np.einsum("xy,xyt->t", f * fbar2, np.exp(-d[:, :, None] * tau)) / (lx * ly)
            for m in range(nbos):
                om = 2 * np.pi * m / beta
                with np.errstate(divide="ignore", invalid="ignore"):
                    term = np.where(np.abs(d) > 1e-12, (f - f2) * d / (d**2 + om**2), beta * f * fbar * (m == 0))
                chi[qx, qy, m] = term.sum() / (lx * ly)
    nu = (2 * np.arange(nfer) + 1) * np.pi / beta
    return chi, 1 / (1j * nu[None, None] - eps[:, :, None]), c_tau, g_tau


def main():
    ok, by_lattice = True, {}
    for run in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as tmp:
            res = dqmc_post.reduce(Path(run), Path(tmp) / "obs.h5", sym=False)
            o = obsfile.read_obs(Path(tmp) / "obs.h5")
        assert o["U"] == 0.0, f"{run} is not a U = 0 run"
        lx, ly, beta, dt = o["Lx"], o["Ly"], o["beta"], o["info"]["dtau"]
        chi, g, c_tau, g_tau = free(lx, ly, beta, o["mu"], o["info"]["L_tau"], o["chi_m"].shape[-1], o["g"].shape[-1])
        d_c = np.abs(o["c_tau"] - c_tau).max()
        d_g = np.abs(o["g_tau"] - g_tau).max()
        # the symmetrized reduction (point group, tau reflection, particle-hole) must give the same free functions
        with tempfile.TemporaryDirectory() as tmp:
            dqmc_post.reduce(Path(run), Path(tmp) / "obs.h5", sym=True)
            osym = obsfile.read_obs(Path(tmp) / "obs.h5")
        d_c = max(d_c, np.abs(osym["c_tau"] - c_tau).max())
        d_g = max(d_g, np.abs(osym["g_tau"] - g_tau).max())
        d_h = np.abs(osym["g_half"] - obsfile.g0_half(lx, ly, beta)).max() if o["mu"] == 0.0 else 0.0
        d_chi = np.abs(o["chi_m"] - chi).max() / np.abs(chi).max()
        d_gw = np.abs(o["g"] / g - 1).max()
        d_sig = np.abs(o["sigma"]).max()
        est_chi = np.nanmax(o["chi_m_quad"]) / np.abs(chi).max()
        est_g = np.nanmax(np.abs(o["g_quad"]) / np.abs(g))
        d_n, d_d = abs(o["density"] - 1.0), abs(o["docc"] - 0.25)
        # requirement: samples exact to rounding; transforms within dtau^2 of the free values (they are O(dtau^4))
        good = d_c < 1e-10 and d_g < 1e-10 and d_h < 1e-10 and d_chi < dt**2 and d_gw < dt**2 and d_n < 1e-10 and d_d < 1e-10
        ok &= good
        by_lattice.setdefault((lx, ly, beta), []).append((dt, d_chi, d_gw))
        print(f"{'PASS' if good else 'FAIL'} {lx}x{ly} beta={beta} dtau={dt:.4f}: samples (raw and symmetrized) C(q,tau) {d_c:.1e}, g(k,tau) {d_g:.1e}, g(k,beta/2) {d_h:.1e}; "
              f"chi_m rel dev {d_chi:.2e} (estimate {est_chi:.1e}), G rel dev {d_gw:.2e} (estimate {est_g:.1e}), "
              f"max |Sigma| {d_sig:.2e}, dtau^2 = {dt**2:.1e}; |n - 1| {d_n:.1e}, |D - 1/4| {d_d:.1e}")
    for key, rows in by_lattice.items():
        rows.sort()
        for (d1, c1, g1), (d2, c2, g2) in zip(rows[:-1], rows[1:]):
            print(f"  {key}: dtau {d2:.4f} -> {d1:.4f}: order of convergence chi {np.log(c2 / c1) / np.log(d2 / d1):.2f}, "
                  f"G {np.log(g2 / g1) / np.log(d2 / d1):.2f}")
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
