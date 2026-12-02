#!/usr/bin/env python3
"""Post-processing of dqmc_run.jl output into the common observable file (obsfile.py).

  dqmc_post.py reduce RUN_DIR --out obs.h5 [--skip-bins K] [--rebin R] [--nbos 4] [--nfer 8] [--no-symmetrize] [--gates F]
  dqmc_post.py extrapolate obs_a.h5 obs_b.h5 [obs_c.h5] --out obs_extrap.h5 [--gates F | --pvalue-min P]
  dqmc_post.py ergodicity RUN_DIR --out e.json [--skip-bins K] [--rebin R] [--gates F]

reduce: RUN_DIR holds the walkers w-*/ of one (lattice, U, beta, dtau). Bins of all walkers are pooled into blocks
(after dropping the first K bins of each walker and merging R consecutive bins) and every quantity gets a
leave-one-block-out jackknife error.
  C(r, tau) -> C(q, tau) -> chi_zz(q, i Omega_m) = int_0^beta dtau e^{i Omega_m tau} C(q, tau), chi_m = 2 chi_zz
  g(r, tau) -> g(k, tau) -> G(k, i nu_n) = -int_0^beta dtau e^{i nu_n tau} g(k, tau)   (g = <c(tau) c+(0)>)
  Sigma(k, i nu_n) = i nu_n - eps_k - 1 / G + U / 2   (the run uses the particle-hole symmetric interaction, mu = 0)
The tau integrals are exact integrals of the not-a-knot cubic spline through the L_tau + 1 samples (error O(dtau^4);
4-point Gauss-Legendre on each interval integrates spline x e^{i w tau} to rounding). The discretization error of
the quadrature is estimated for every quantity from the same rule on every second sample: |I(dtau) - I(2 dtau)| / 15
(written as chi_m_quad, g_quad; the full difference is a strict bound). It is separate from the Trotter error of the
samples themselves, O(dtau^2), which `extrapolate` removes.

Symmetrization (default on; each is an exact symmetry of the sampled ensemble, and the violation before
symmetrizing is written in units of its error): tau -> beta - tau for C(q, tau); the lattice point group for C and g;
particle-hole symmetry at half filling, g(k, tau) = g(k + Q, beta - tau).

The jackknife is done twice, with the bin size asked for and with twice that; the signed growth
sqrt(2 n2 / n) err(2b) / err(b) - 1 per element is written as <name>_plateau (the registered one-sided binning-plateau
test reads it; plateau_threshold.py). Each walker is also jackknifed on its own blocks, and a pooled-variance F test of
the walker estimates gives a p-value per element, <name>_walker_p (the registered walker-consistency test). With a gates file (default
../gates.toml) the spread std_q ln E_m(q) over F3's momentum list is jackknifed too (e_spread).

extrapolate: two or three reduced files of the same lattice, U and beta at different dtau. Per element, weighted least
squares Q(dtau) = Q0 + a dtau^2 (independent errors). With three runs the fit has a p-value: where it is below
[dqmc] extrapolation_pvalue_min of the gates file, the value at the smallest dtau is kept, with its own error, and
|Q0 - Q(dtau_min)| is written as <name>_trotter_sys (zero elsewhere). <name>_fit_p holds the p-values. Per element the
largest plateau growth and the smallest walker p-value of the runs are kept.

ergodicity (amendment A9): a run with --spinx 1 whose walkers started hot and Neel (dqmc_run.jl --start). At the
momenta of the check ((pi, pi) and G2's zone-boundary list) it reads, against a tolerance of [dqmc.ergodicity]
tolerance_rel times the pooled value:
  E1  S_xx(q) - S_zz(q) at equal time (spin rotation invariance; the transverse estimator is usable at tau = 0 only),
      jackknifed on the difference;
  E2  hot-start mean minus Neel-start mean of S_zz(q) and chi_m(q, 0), each group jackknifed on its own blocks.
Element: pass if |d| + 2 sigma <= limit and sigma <= limit / 3; fail if |d| - z sigma > limit, z the two-sided normal
quantile at Sidak level fail_alpha over the elements; else inconclusive. The run is read only if its walkers are complete
with the registered thermalization and measurements, at least walkers_per_start_min of each start, and S_zz, S_xx,
their difference and chi_m(q, 0) pass the binning-plateau test (A3, within walkers: each walker's blocks shifted to the
pooled mean, so a start offset is left to E2 and the walker test); otherwise "inconclusive". The walker test (A6) on the
same elements across all walkers: a failure reads "fail" (the walkers disagree, whatever their start).
With the density-channel field (amendment A13, dqmc_run.jl --hst density) the ordered start is "uniform" and every
configuration is spin-rotation invariant, so E1 is not read: T0 instead records the largest |S_xx - S_zz| over every bin
(when --spinx 1 was on) and the largest |sgn - 1| (both registered at machine level). The plateau and walker tests and
the Sidak bound then run over the E2 elements only, and --spinx is optional. Every run also reports the
rotation-invariant estimator (S_xx + S_yy + S_zz)/3 = (2 S_xx + S_zz)/3 and (2 chi_xx(q, 0) + chi_zz(q, 0))/3 per start
group where S_xx was measured (with the density field it equals the S_zz values).
"""
from __future__ import annotations

import argparse
import glob
import re
import tomllib
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import chi2 as chi2_dist

import obsfile
from plateau_threshold import walker_p

GL_X, GL_W = np.polynomial.legendre.leggauss(4)


def fourier_spline(y: np.ndarray, beta: float, omegas: np.ndarray) -> np.ndarray:
    """int_0^beta y(tau) e^{i w tau} dtau for samples y[..., l] at tau_l = l beta / L, l = 0..L (last axis), for each
    w in omegas: exact integral of the not-a-knot cubic spline. Returns [..., len(omegas)] complex."""
    n = y.shape[-1] - 1
    tau = np.linspace(0.0, beta, n + 1)
    h = beta / n
    nodes = (tau[:-1, None] + 0.5 * h * (GL_X[None, :] + 1.0)).ravel()
    weights = np.tile(0.5 * h * GL_W, n)
    vals = CubicSpline(tau, y, axis=-1, bc_type="not-a-knot")(nodes)  # [..., n * 4]
    return np.einsum("...t,tw->...w", vals * weights, np.exp(1j * nodes[:, None] * np.asarray(omegas)[None, :]))


def quad_error(y: np.ndarray, beta: float, omegas: np.ndarray, full: np.ndarray) -> np.ndarray:
    """Richardson estimate of the quadrature error of `full` = fourier_spline(y): |I(h) - I(2h)| / 15 (L even)."""
    if (y.shape[-1] - 1) % 2:
        return np.full(full.shape, np.nan)
    return np.abs(full - fourier_spline(y[..., ::2], beta, omegas)) / 15.0


# ------------------------------------------------------------------------------------------------------ reading

def read_run(run_dir: Path, skip_bins: int, with_spinx: bool = False) -> dict:
    walkers = sorted(glob.glob(str(run_dir / "w-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
    assert walkers, f"no walkers in {run_dir}"
    params, out = None, {"cz": [], "g": [], "sgn": [], "docc": [], "dens": [], "walker": [], "cx": []}
    status, starts, by_walker = [], {}, {}
    imag = [0.0]

    def real(a):  # position-space correlations of this real Hamiltonian are real: keep the real part, record the rest
        if np.iscomplexobj(a):
            imag[0] = max(imag[0], float(np.abs(a.imag).max()))
            return np.ascontiguousarray(a.real)
        return a

    for w in walkers:
        p = tomllib.loads((Path(w) / "params.toml").read_text())
        if params is None:
            params = p
        for k in ("Lx", "Ly", "U", "beta", "L_tau", "mu", "binsize", "nupdates"):
            assert p[k] == params[k], f"walker {w} has a different {k}"
        st = tomllib.loads((Path(w) / "status.toml").read_text()) if (Path(w) / "status.toml").exists() else {}
        status.append(st)  # an empty entry for a walker without status: counted as incomplete
        starts[p["walker"]] = p.get("start", "hot")
        by_walker[p["walker"]] = p
        n_done = st.get("bins_done", 0)
        bins = sorted(glob.glob(str(Path(w) / "bins" / "pID-0" / "bin-*.h5")), key=lambda s: int(re.findall(r"bin-(\d+)\.h5$", s)[0]))
        bins = [b for b in bins if int(re.findall(r"bin-(\d+)\.h5$", b)[0]) <= n_done] if n_done else bins
        for b in bins[skip_bins:]:
            with h5py.File(b, "r") as f:
                td = f["CORRELATIONS/STANDARD/TIME-DISPLACED"]
                # HDF5.jl stores the Julia array [x, y, l, pair] with reversed dimensions
                out["cz"].append(real(td["spin_z/POSITION"][0].transpose(2, 1, 0)))
                out["g"].append(real(td["greens/POSITION"][0].transpose(2, 1, 0)))
                if with_spinx and "spin_x" in td:
                    out["cx"].append(real(td["spin_x/POSITION"][0].transpose(2, 1, 0)))
                out["sgn"].append(f["GLOBAL/sgn"][()])
                out["docc"].append(f["GLOBAL/double_occ"][()])
                out["dens"].append(f["GLOBAL/density"][()])
                out["walker"].append(p["walker"])
    res = {k: np.array(v) for k, v in out.items() if len(v)}
    res["params"], res["status"], res["n_walkers"], res["max_imag_dropped"] = params, status, len(walkers), imag[0]
    res["starts"], res["params_by_walker"] = starts, by_walker
    return res


def rebin(x: np.ndarray, walker: np.ndarray, r: int) -> tuple[np.ndarray, np.ndarray]:
    """Means of r consecutive bins within each walker (a walker's incomplete last group is dropped)."""
    if r == 1:
        return x, walker
    xs, ws = [], []
    for w in np.unique(walker):
        xw = x[walker == w]
        n = (len(xw) // r) * r
        if n:
            xs.append(xw[:n].reshape((n // r, r) + xw.shape[1:]).mean(axis=1))
            ws.append(np.full(n // r, w))
    return np.concatenate(xs), np.concatenate(ws)


# -------------------------------------------------------------------------------------------------- symmetries

def to_momentum(c_r: np.ndarray) -> np.ndarray:
    """X(q) = sum_r e^{-i q r} X(r) on axes (0, 1) of [x, y, ...]."""
    return np.fft.fftn(c_r, axes=(0, 1))


def point_group(x: np.ndarray) -> np.ndarray:
    """Average of [qx, qy, ...] over the mirrors qx -> -qx, qy -> -qy and, on a square grid, qx <-> qy."""
    def mx(a):
        return np.roll(a[::-1], 1, axis=0)

    def my(a):
        return np.roll(a[:, ::-1], 1, axis=1)

    y = 0.25 * (x + mx(x) + my(x) + mx(my(x)))
    if x.shape[0] == x.shape[1]:
        y = 0.5 * (y + np.swapaxes(y, 0, 1))
    return y


def symmetrize(cq: np.ndarray, gk: np.ndarray, on: bool, half_filled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """cq[qx, qy, l], gk[kx, ky, l] (complex block means) -> real symmetrized arrays. The particle-hole average is
    taken only at half filling (the run's mu = 0)."""
    if not on:
        return cq.real, gk.real
    lx, ly = gk.shape[:2]
    cq = point_group(0.5 * (cq.real + cq.real[..., ::-1]))
    gk = point_group(gk.real)
    if half_filled and lx % 2 == 0 and ly % 2 == 0:  # particle-hole: g(k, tau) = g(k + Q, beta - tau)
        gk = 0.5 * (gk + np.roll(gk, (lx // 2, ly // 2), axis=(0, 1))[..., ::-1])
    return cq, gk


# ----------------------------------------------------------------------------------------------------- reduce

def observables(cz_r, g_r, sgn, docc, dens, p: dict, nbos: int, nfer: int, sym: bool) -> dict:
    """All quantities from block means (ratio to the mean sign)."""
    beta, u = p["beta"], p["U"]
    lx, ly = p["Lx"], p["Ly"]
    s = sgn.real
    cq, gk = symmetrize(to_momentum(cz_r) / s, to_momentum(g_r) / s, sym, p["mu"] == 0.0)
    om = 2 * np.pi * np.arange(nbos) / beta
    nu = (2 * np.arange(nfer) + 1) * np.pi / beta
    chi = 2.0 * fourier_spline(cq, beta, om).real
    g = -fourier_spline(gk, beta, nu)
    sigma = 1j * nu[None, None, :] - obsfile.eps_k(lx, ly)[:, :, None] + p["mu"] - 1.0 / g + 0.5 * u
    assert (gk.shape[-1] - 1) % 2 == 0, "L_tau must be even for G(k, beta/2)"
    out = {"chi_m": chi, "g": g, "sigma": sigma, "docc": docc.real / s, "density": dens.real / s,
           "s_zz": cq[..., 0], "c_tau": cq, "g_tau": gk, "g_half": gk[..., (gk.shape[-1] - 1) // 2]}
    out.update(obsfile.derived(chi, beta, p.get("spread_q")))
    return out


def jackknife(blocks: dict, fn) -> tuple[dict, dict]:
    """fn(means of blocks) on the full sample and on each leave-one-out sample; returns (values, errors); errors of
    complex arrays are given for the real and imaginary parts separately (complex array re + i im)."""
    n = len(next(iter(blocks.values())))
    tot = {k: v.sum(axis=0) for k, v in blocks.items()}
    full = fn({k: v / n for k, v in tot.items()})
    acc = {k: np.zeros(np.shape(v), dtype=np.result_type(v, float)) for k, v in full.items()}
    acc2 = {k: np.zeros(np.shape(v), dtype=np.result_type(v, float)) for k, v in full.items()}
    for i in range(n):
        loo = fn({k: (tot[k] - v[i]) / (n - 1) for k, v in blocks.items()})
        for k, v in loo.items():
            d = np.asarray(v) - np.asarray(full[k])
            acc[k] += d
            acc2[k] += d.real**2 + (1j * d.imag**2 if np.iscomplexobj(d) else 0.0)
    err = {}
    for k in full:
        # sum_i (x_i - xbar)^2 with xbar the mean of the leave-one-out values
        m = acc[k] / n
        var = acc2[k] - n * (m.real**2 + (1j * m.imag**2 if np.iscomplexobj(m) else 0.0))
        fac = (n - 1) / n
        with np.errstate(invalid="ignore"):  # nan where the quantity is undefined in a sample (e_pole outside 0 < r < 1)
            err[k] = np.sqrt(np.maximum(fac * var.real, 0.0)) + (1j * np.sqrt(np.maximum(fac * var.imag, 0.0)) if np.iscomplexobj(var) else 0.0)
    return full, err


def autocorrelation(series: np.ndarray, walker: np.ndarray) -> dict:
    """Binning analysis of one scalar per bin: the standard error of the mean with 1, 2, 4, ... consecutive bins of
    each walker merged, tau_int = (largest / first)^2 / 2 in units of one bin, and the walker test: the variance of
    the walker means over the variance expected from the within-walker errors (about 1 for equilibrated,
    independent walkers)."""
    errs, r = [], 1
    while True:
        x, _ = rebin(series, walker, r)
        if len(x) < 8:
            break
        errs.append(float(x.std(ddof=1) / np.sqrt(len(x))))
        r *= 2
    ws = np.unique(walker)
    means = np.array([series[walker == w].mean() for w in ws])
    within = np.array([series[walker == w].var(ddof=1) / max((walker == w).sum(), 1) if (walker == w).sum() > 1 else np.nan for w in ws])
    ratio = float(means.var(ddof=1) / np.nanmean(within)) if len(ws) > 1 else float("nan")
    grow = max(errs) / errs[0] if errs and errs[0] > 0 else float("nan")
    return {"stderr_by_binning": errs, "error_growth": grow, "tau_int_bins": 0.5 * grow**2,
            "walker_variance_ratio": ratio, "walker_means": means.tolist()}


PLATEAU = ("chi_m", "r", "e_pole", "docc", "sigma", "g_half", "e_spread")  # sigma: imaginary part


def reduce(run_dir: Path, out: Path, skip_bins: int = 0, rebin_by: int = 1, nbos: int = 4, nfer: int = 8,
           sym: bool = True, gates_path: Path | None = None) -> dict:
    raw = read_run(run_dir, skip_bins)
    p = raw["params"]
    beta, lx, ly = p["beta"], p["Lx"], p["Ly"]
    p["spread_q"] = obsfile.spread_q_list(obsfile.load_gates(gates_path), lx, ly)
    fn = lambda m: observables(m["cz"], m["g"], m["sgn"], m["docc"], m["dens"], p, nbos, nfer, sym)

    def jk(r):
        blocks = {}
        for k in ("cz", "g", "sgn", "docc", "dens"):
            blocks[k], wb = rebin(raw[k], raw["walker"], r)
        assert len(wb) >= 4, f"only {len(wb)} blocks at bin merging {r}"
        return blocks, len(wb), jackknife(blocks, fn)

    blocks, n, (full, err) = jk(rebin_by)
    # binning plateau: the same jackknife with twice the bin size (left out if that leaves fewer than 4 blocks)
    n2 = len(rebin(raw["sgn"], raw["walker"], 2 * rebin_by)[1])
    err2 = jk(2 * rebin_by)[2][1] if n2 >= 4 else {}
    plateau = {}
    for k in PLATEAU:
        if k in err and k in err2:
            e1, e2 = (err[k].imag, err2[k].imag) if k == "sigma" else (err[k], err2[k])
            with np.errstate(divide="ignore", invalid="ignore"):  # signed (one-sided test); sqrt(2 n2 / n): unpaired last blocks
                plateau[k] = np.where(e1 > 0, np.sqrt(2.0 * n2 / n) * e2 / e1 - 1.0, 0.0)
    # walker consistency: each walker jackknifed on its own blocks (at the bin size asked for)
    wv, we, wn = {k: [] for k in PLATEAU}, {k: [] for k in PLATEAU}, []
    for w in np.unique(raw["walker"]):
        sel = raw["walker"] == w
        wb = {k: rebin(raw[k][sel], raw["walker"][sel], rebin_by)[0] for k in ("cz", "g", "sgn", "docc", "dens")}
        if len(wb["sgn"]) < 4:
            continue
        wn.append(len(wb["sgn"]))
        fw, ew = jackknife(wb, fn)
        for k in PLATEAU:
            if k in fw:
                wv[k].append(np.imag(fw[k]) if k == "sigma" else np.real(fw[k]))
                we[k].append(np.imag(ew[k]) if k == "sigma" else np.real(ew[k]))
    walker_pv = {k: walker_p(np.array(wv[k], float), np.array(we[k], float), wn) for k in PLATEAU if len(wv[k]) > 1}

    # quadrature error estimates on the full-sample means
    om = 2 * np.pi * np.arange(nbos) / beta
    nu = (2 * np.arange(nfer) + 1) * np.pi / beta
    chi_quad = 2.0 * quad_error(full["c_tau"], beta, om, 0.5 * full["chi_m"])
    g_quad = quad_error(full["g_tau"], beta, nu, -full["g"])
    # symmetry violations before symmetrizing, in units of the standard error over blocks
    cq_b, gk_b = to_momentum(blocks["cz"].transpose(1, 2, 3, 0)), to_momentum(blocks["g"].transpose(1, 2, 3, 0))

    def violation(d, scale):  # d[..., block]; differences at rounding level (identical by construction) are left out
        m = d.mean(axis=-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.abs(m) / (d.std(axis=-1, ddof=1) / np.sqrt(d.shape[-1]))
        z = np.where(np.isfinite(z) & (np.abs(m) > 1e-9 * scale), z, np.nan)
        return float(np.nanmax(z)) if np.isfinite(z).any() else 0.0

    c_scale, g_scale = float(np.abs(cq_b).max()), float(np.abs(gk_b).max())
    diag = {"c_tau_reflection_max_sigma": violation(cq_b.real - cq_b.real[:, :, ::-1], c_scale),
            "c_imag_max_sigma": violation(cq_b.imag, c_scale),
            "g_particle_hole_max_sigma": violation(gk_b.real - np.roll(gk_b.real, (lx // 2, ly // 2), axis=(0, 1))[:, :, ::-1], g_scale)
            if lx % 2 == 0 and ly % 2 == 0 else None}
    # autocorrelation of representative scalars, from the unmerged bins
    cq_bins = to_momentum(raw["cz"].transpose(1, 2, 3, 0)).real  # [qx, qy, l, bin]
    w_tau = np.full(cq_bins.shape[2], beta / (cq_bins.shape[2] - 1))
    w_tau[[0, -1]] *= 0.5
    chi0_bins = 2.0 * np.einsum("xylb,l->xyb", cq_bins, w_tau)  # trapezoid: for the time series only
    zb = obsfile.zone_boundary_path(lx, ly)
    auto = {"chi_m0_pipi": autocorrelation(chi0_bins[lx // 2, ly // 2], raw["walker"]),
            "docc": autocorrelation(raw["docc"].real, raw["walker"])}
    for ix, iy in zb:
        auto[f"chi_m0_q{ix}_{iy}"] = autocorrelation(chi0_bins[ix, iy], raw["walker"])
    st = raw["status"]
    info = {
        "code": "dqmc_run.jl + dqmc_post.py", "run_dir": str(run_dir), "dtau": p["dtau"], "L_tau": p["L_tau"],
        "field": p.get("hst", "HubbardSpinHirschHST"), "sign_max_abs_dev": float(np.max(np.abs(np.asarray(raw["sgn"]) - 1.0))),
        "n_walkers": raw["n_walkers"], "starts": [raw["starts"][w] for w in sorted(raw["starts"])], "bins_per_walker_used": [int((raw["walker"] == w).sum()) for w in np.unique(raw["walker"])],
        "binsize": p["binsize"], "nupdates": p["nupdates"], "skip_bins": skip_bins, "rebin": rebin_by, "n_blocks": n,
        "symmetrized": sym, "mean_sign": float(blocks["sgn"].real.mean()),
        "quadrature": {"rule": "not-a-knot cubic spline, exact integral; estimate |I(h) - I(2h)| / 15",
                       "chi_m_max_rel": float(np.nanmax(chi_quad / np.abs(full["chi_m"]).max())),
                       "g_max_rel": float(np.nanmax(np.abs(g_quad) / np.abs(full["g"])))},
        "symmetry_violation": diag, "autocorrelation": auto,
        "acceptance": {k: [s.get(k) for s in st] for k in ("local_acceptance", "reflection_acceptance", "swap_acceptance")},
        "n_stab": [s.get("n_stab") for s in st], "dG_worst": [s.get("dG_worst_this_invocation") for s in st],
        "dG_last": [s.get("dG_last") for s in st], "ntherm": p["ntherm"], "walkers_complete": [bool(s.get("complete")) for s in st],
        "n_blocks_2b": n2, "spread_q": p["spread_q"], "max_imag_part_of_position_correlations": raw["max_imag_dropped"],
        "binning_plateau_max": {k: float(np.nanmax(v)) for k, v in plateau.items()},
        "walker_p_min": {k: (float(np.nanmin(v)) if np.isfinite(v).any() else None) for k, v in walker_pv.items()},
        "core_seconds": float(sum(s.get("wall_s_therm", 0.0) + s.get("wall_s_meas", 0.0) for s in st)),
        "max_rss_GB": [s.get("max_rss_GB") for s in st],
        "trotter": "not extrapolated: values carry the O(dtau^2) Trotter error of this dtau",
    }
    data = {"chi_m": full["chi_m"], "chi_m_err": err["chi_m"], "chi_m_quad": chi_quad,
            "sigma": full["sigma"], "sigma_err_re": err["sigma"].real, "sigma_err_im": err["sigma"].imag,
            "g": full["g"], "g_err_re": err["g"].real, "g_err_im": err["g"].imag, "g_quad": g_quad,
            "docc": full["docc"], "docc_err": err["docc"], "density": full["density"], "density_err": err["density"],
            "r": full["r"], "r_err": err["r"], "e_pole": full["e_pole"], "e_pole_err": err["e_pole"],
            "s_zz": full["s_zz"], "s_zz_err": err["s_zz"], "c_tau": full["c_tau"], "c_tau_err": err["c_tau"],
            "g_tau": full["g_tau"], "g_tau_err": err["g_tau"], "g_half": full["g_half"].real, "g_half_err": err["g_half"].real,
            "sigma_quad": np.abs(g_quad / full["g"] ** 2)}
    if "e_spread" in full:
        data.update({"e_spread": full["e_spread"], "e_spread_err": err["e_spread"], "spread_q": np.array(p["spread_q"])})
    data.update({k + "_plateau": v for k, v in plateau.items()})
    data.update({k + "_walker_p": v for k, v in walker_pv.items()})
    obsfile.write_obs(out, method="dqmc", lx=lx, ly=ly, u=p["U"], beta=beta, data=data, info=info, mu=0.5 * p["U"] + p["mu"])
    return {"data": data, "info": info}


# ------------------------------------------------------------------------------------------------ extrapolate

EXTRAP = (("chi_m", "chi_m_err"), ("docc", "docc_err"), ("density", "density_err"), ("r", "r_err"),
          ("e_pole", "e_pole_err"), ("s_zz", "s_zz_err"), ("g_half", "g_half_err"), ("e_spread", "e_spread_err"))
EXTRAP_COMPLEX = (("sigma", "sigma_err_re", "sigma_err_im"), ("g", "g_err_re", "g_err_im"))


def fit_dtau2(x: np.ndarray, vals: np.ndarray, errs: np.ndarray):
    """Weighted least squares vals[i] = a + b x[i] per element (x = dtau^2). Returns a, sigma_a, b and the p-value of
    the fit (chi^2 with len(x) - 2 degrees of freedom; nan for two points and for elements without a positive error
    in every run, which are fitted unweighted)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(errs > 0, 1.0 / errs**2, 0.0)
    weighted = (w > 0).all(axis=0)
    w = np.where(weighted[None], w, 1.0)
    xs = x.reshape((-1,) + (1,) * (vals.ndim - 1))
    s0, s1, s2 = w.sum(0), (w * xs).sum(0), (w * xs**2).sum(0)
    t0, t1 = (w * vals).sum(0), (w * xs * vals).sum(0)
    det = s0 * s2 - s1**2
    a = (s2 * t0 - s1 * t1) / det
    b = (s0 * t1 - s1 * t0) / det
    # a = sum_i c_i vals_i with c_i = w_i (s2 - s1 x_i) / det; independent errors
    c = w * (s2 - s1 * xs) / det
    sig = np.where(weighted, np.sqrt((c**2 * np.where(weighted[None], errs, 0.0) ** 2).sum(0)), 0.0)
    if len(x) > 2:
        chi2 = (w * (vals - a - b * xs) ** 2).sum(0)
        pval = np.where(weighted, chi2_dist.sf(chi2, len(x) - 2), np.nan)
    else:
        pval = np.full(np.shape(a), np.nan)
    return a, sig, b, pval


def extrap_rule(x: np.ndarray, vals: np.ndarray, errs: np.ndarray, pmin: float) -> dict:
    """The registered rule (gates.toml [dqmc]): Q0 of the fit Q = Q0 + a dtau^2; where the fit's p-value is below
    pmin, Q at the smallest dtau with its own error, and |Q0 - Q(dtau_min)| as the Trotter systematic.
    Runs are ordered by increasing dtau."""
    a, sig, b, pval = fit_dtau2(x, vals, errs)
    with np.errstate(invalid="ignore"):
        rej = pval < pmin
    return {"val": np.where(rej, vals[0], a), "err": np.where(rej, errs[0], sig), "sys": np.where(rej, np.abs(a - vals[0]), 0.0),
            "p": pval, "slope": b, "fit0": a}


def extrapolate(paths: list[Path], out: Path, pmin: float | None = None, gates_path: Path | None = None) -> dict:
    runs = sorted((obsfile.read_obs(p) for p in paths), key=lambda r: r["info"]["dtau"])
    assert 2 <= len(runs) <= 3
    for r in runs[1:]:
        for k in ("Lx", "Ly", "U", "beta"):
            assert r[k] == runs[0][k], f"runs differ in {k}"
    if pmin is None:
        gates = obsfile.load_gates(gates_path)
        assert gates is not None, "no gates file: give --pvalue-min"
        pmin = gates["dqmc"]["extrapolation_pvalue_min"]
    dt = np.array([r["info"]["dtau"] for r in runs])
    x = dt**2
    data, rejected, pmin_seen = {}, {}, {}
    for name, ename in EXTRAP:
        if not all(name in r for r in runs):
            continue
        f = extrap_rule(x, np.array([r[name] for r in runs], float), np.array([r[ename] for r in runs], float), pmin)
        data.update({name: f["val"], ename: f["err"], name + "_trotter_sys": f["sys"], name + "_fit_p": f["p"],
                     name + "_slope": f["slope"], name + "_fit0": f["fit0"]})
        rejected[name] = int(np.sum(f["sys"] > 0))
        pmin_seen[name] = float(np.nanmin(f["p"])) if np.isfinite(f["p"]).any() else None
    for name, ere, eim in EXTRAP_COMPLEX:
        fr = extrap_rule(x, np.array([r[name].real for r in runs]), np.array([r[ere] for r in runs]), pmin)
        fi = extrap_rule(x, np.array([r[name].imag for r in runs]), np.array([r[eim] for r in runs]), pmin)
        data.update({name: fr["val"] + 1j * fi["val"], ere: fr["err"], eim: fi["err"],
                     name + "_trotter_sys_re": fr["sys"], name + "_trotter_sys_im": fi["sys"],
                     name + "_fit_p_re": fr["p"], name + "_fit_p_im": fi["p"], name + "_slope": fr["slope"] + 1j * fi["slope"]})
        rejected[name] = int(np.sum(fr["sys"] > 0) + np.sum(fi["sys"] > 0))
        pmin_seen[name] = float(np.nanmin(fi["p"])) if np.isfinite(fi["p"]).any() else None
    r0 = runs[0]  # the smallest dtau
    for k in ("chi_m_quad", "sigma_quad", "g_quad", "spread_q"):
        if k in r0:
            data[k] = r0[k]
    for k in PLATEAU:  # the worst of the runs, per element
        if all(k + "_plateau" in r for r in runs):
            data[k + "_plateau"] = np.max([r[k + "_plateau"] for r in runs], axis=0)
        if all(k + "_walker_p" in r for r in runs):
            data[k + "_walker_p"] = np.fmin.reduce([r[k + "_walker_p"] for r in runs])  # nan where untestable
    keep = ("dtau", "L_tau", "field", "n_walkers", "starts", "n_blocks", "n_blocks_2b", "bins_per_walker_used", "ntherm", "dG_last", "dG_worst", "walkers_complete",
            "quadrature", "symmetry_violation", "autocorrelation", "mean_sign", "sign_max_abs_dev", "binning_plateau_max", "walker_p_min",
            "acceptance")
    info = {"code": "dqmc_run.jl + dqmc_post.py", "extrapolated": True, "dtau": 0.0, "dtau_runs": dt.tolist(),
            "sources": [str(p) for p in paths],
            "fit": "Q = Q0 + a dtau^2, weighted least squares, independent errors; elements with p < pvalue_min keep "
                   "Q(dtau_min) and carry |Q0 - Q(dtau_min)| in <name>_trotter_sys",
            "pvalue_min": pmin, "elements_below_pvalue_min": rejected, "smallest_p": pmin_seen,
            "spread_q": r0["info"].get("spread_q"),
            "core_seconds": float(sum(r["info"].get("core_seconds", 0.0) for r in runs)),
            "per_run": [{k: r["info"].get(k) for k in keep} for r in runs]}
    obsfile.write_obs(out, method="dqmc", lx=r0["Lx"], ly=r0["Ly"], u=r0["U"], beta=r0["beta"], data=data, info=info, mu=r0["mu"])
    return {"data": data, "info": info}


# ------------------------------------------------------------------------------------------------ ergodicity

def ergodicity(run_dir: Path, out: Path, skip_bins: int = 0, rebin_by: int = 1, gates_path: Path | None = None) -> dict:
    """Amendment A9 (module docstring)."""
    import json
    gates = obsfile.load_gates(gates_path)
    erg, band = gates["dqmc"]["ergodicity"], gates["reading"]["band_sigmas"]
    tol, frac = erg["tolerance_rel"], gates["noise"]["max_fraction_of_gate"]
    raw = read_run(run_dir, skip_bins, with_spinx=True)
    p = raw["params"]
    dens = p.get("hst") == "HubbardDensityHirschHST"  # amendment A13
    ordered = "uniform" if dens else "neel"
    has_x = "cx" in raw and len(raw["cx"]) == len(raw["cz"])
    assert has_x or dens, "the run has no spin_x correlations (--spinx 1)"
    assert all(pw.get("hst", "HubbardSpinHirschHST") == p.get("hst", "HubbardSpinHirschHST") for pw in raw["params_by_walker"].values()), "walkers of different fields"
    beta, lx, ly = p["beta"], p["Lx"], p["Ly"]
    zb = obsfile.gate_list(gates, "gates", "G2_single_pole_E", "q", lx, ly) or [tuple(x) for x in obsfile.zone_boundary_path(lx, ly)]
    qs = [(lx // 2, ly // 2)] + [tuple(q) for q in zb]
    om0 = np.zeros(1)

    def fn(m):
        s = m["sgn"].real
        z = point_group(to_momentum(m["cz"]).real / s)
        cq = 0.5 * (z + z[..., ::-1])
        chi0 = 2.0 * fourier_spline(cq, beta, om0).real[..., 0]
        out = {"s_zz": z[..., 0], "chi0": chi0}
        if has_x:
            x = point_group(to_momentum(m["cx"]).real / s)
            cx = 0.5 * (x + x[..., ::-1])
            chix0 = 2.0 * fourier_spline(cx, beta, om0).real[..., 0]
            out.update({"s_xx": x[..., 0], "d_xz": x[..., 0] - z[..., 0], "s_rot": (2.0 * x[..., 0] + z[..., 0]) / 3.0,
                        "chi0_rot": (2.0 * chix0 + chi0) / 3.0})
        return out

    keys = ("cz", "cx", "sgn") if has_x else ("cz", "sgn")

    def jack(sel):
        b = {k: rebin(raw[k][sel], raw["walker"][sel], rebin_by)[0] for k in keys}
        return jackknife(b, fn), len(b["sgn"])

    (full, err), n_all = jack(np.ones(len(raw["sgn"]), bool))
    qs = [tuple(int(x) for x in q) for q in qs]
    n_el = (2 if dens else 3) * len(qs)  # E1 per q (spin field only); E2 for S_zz and chi_m(q, 0) per q
    from scipy.stats import norm
    from plateau_threshold import threshold, walker_cut
    z_fail = float(norm.ppf(1.0 - (1.0 - (1.0 - erg["fail_alpha"]) ** (1.0 / n_el)) / 2.0))

    # validity (amendment A9 as revised): registered statistics, both starts, and the A3 / A6 tests on what is read
    st, starts, pw = raw["status"], raw["starts"], raw["params_by_walker"]
    # measurements actually read (bins on disk up to bins_done, after skip_bins), per walker
    n_meas = {w: int((raw["walker"] == w).sum()) * int(p["binsize"]) for w in starts}
    valid = {"walkers_complete": all(bool(x.get("complete")) for x in st) and len(st) == raw["n_walkers"],
             "thermalization": all(int(pw[w]["ntherm"]) >= erg["thermalization_sweeps_min"] for w in pw),
             "measurements_read": n_meas, "measurements": min(n_meas.values()) >= erg["measurements_per_walker_min"],
             "starts": min(list(starts.values()).count("hot"), list(starts.values()).count(ordered)) >= erg["walkers_per_start_min"]}
    keys_read = ("s_zz", "chi0") if dens else ("s_zz", "s_xx", "d_xz", "chi0")
    # A3 plateau within walkers: each walker's blocks are shifted to the pooled mean first, so an offset between walkers
    # (a start dependence, which the walker test and E2 read) does not pass for autocorrelation
    dm = {}
    for k in keys:
        x = raw[k].astype(np.result_type(raw[k], float)).copy()
        mu = x.mean(axis=0)
        for w in starts:
            sel = raw["walker"] == w
            x[sel] += mu - x[sel].mean(axis=0)
        dm[k] = x
    b1 = {k: rebin(dm[k], raw["walker"], rebin_by)[0] for k in keys}
    b2 = {k: rebin(dm[k], raw["walker"], 2 * rebin_by)[0] for k in keys}
    n1, n2 = len(b1["sgn"]), len(b2["sgn"])
    e1, e2 = jackknife(b1, fn)[1], jackknife(b2, fn)[1]
    g = [float(np.sqrt(2.0 * n2 / n1) * e2[k][q] / e1[k][q] - 1.0) if e1[k][q] > 0 else float("nan") for k in keys_read for q in qs]
    gmax = float(np.max(g))  # NaN if any element is not testable
    c_pl = threshold(n1, len(keys_read) * len(qs), gates["dqmc"]["binning_plateau"]["alpha"], n_pairs=n2)
    # A6 walker test across all walkers on the same elements; every walker must be testable
    wv, we, wn = {k: [] for k in keys_read}, {k: [] for k in keys_read}, []
    short = []
    for w in sorted(starts):
        sel = raw["walker"] == w
        bw = {k: rebin(raw[k][sel], raw["walker"][sel], rebin_by)[0] for k in keys}
        if len(bw["sgn"]) < 4:
            short.append(w)
            continue
        wn.append(len(bw["sgn"]))
        fw, ew = jackknife(bw, fn)
        for k in keys_read:
            wv[k].append([fw[k][q] for q in qs])
            we[k].append([ew[k][q] for q in qs])
    pall = np.concatenate([np.ravel(walker_p(np.array(wv[k], float), np.array(we[k], float), wn)) for k in keys_read]) if len(wn) > 1 else np.array([np.nan])
    pmin = float(np.min(pall))  # NaN if any element is not testable
    cut = walker_cut(len(keys_read) * len(qs), gates["dqmc"]["walker_test"]["alpha"])
    valid.update({"plateau_max": gmax, "plateau_threshold": c_pl, "plateau_ok": bool(gmax <= c_pl),
                  "walkers_too_short": short, "walker_p_min": pmin, "walker_cut": cut,
                  "walker_test_testable": bool(not short and np.isfinite(pmin))})
    walkers_disagree = bool(np.isfinite(pmin) and pmin < cut)
    usable = all(valid[k] for k in ("walkers_complete", "thermalization", "measurements", "starts", "plateau_ok", "walker_test_testable"))

    def read(d, sig, limit):
        if not (np.isfinite(d) and np.isfinite(sig)):
            return "inconclusive"
        if abs(d) + band * sig <= limit and sig <= frac * limit:
            return "pass"
        return "fail" if abs(d) - z_fail * sig > limit else "inconclusive"

    rows = []
    t0 = None
    if dens:  # T0 (A13): identities of the density field at machine level, over every bin read
        sg = np.asarray(raw["sgn"])
        a13 = gates["dqmc"]["A13"]
        t0 = {"max_abs_sign_minus_1": float(np.max(np.abs(sg - 1.0))),
              "max_abs_sxx_minus_szz": float(np.max(np.abs(raw["cx"] - raw["cz"]))) if has_x else None,
              "max_abs_szz": float(np.max(np.abs(raw["cz"]))),
              "note": "S_xx - S_zz on the real parts of the per-bin correlations (read_run keeps the real parts)"}
        t0["sign"] = [t0["max_abs_sign_minus_1"], "<=", a13["T0_sign_tol"], bool(t0["max_abs_sign_minus_1"] <= a13["T0_sign_tol"])]
        if has_x:
            t0["sxx_szz"] = [t0["max_abs_sxx_minus_szz"], "<=", a13["T0_sxx_szz_tol"],
                             bool(t0["max_abs_sxx_minus_szz"] <= a13["T0_sxx_szz_tol"])]
        t0["pass"] = bool(t0["sign"][3] and (t0["sxx_szz"][3] if has_x else True))
    for q in ([] if dens else qs):
        lim = tol * abs(full["s_zz"][q])
        d, sg = float(full["d_xz"][q]), float(err["d_xz"][q])
        rows.append({"test": "E1", "q": list(q), "quantity": "S_xx - S_zz", "s_zz": float(full["s_zz"][q]), "s_zz_err": float(err["s_zz"][q]),
                     "s_xx": float(full["s_xx"][q]), "s_xx_err": float(err["s_xx"][q]), "diff": d, "sigma": sg, "limit": lim,
                     "outcome": read(d, sg, lim)})
    groups = {}
    for g in ("hot", ordered):
        ws = [w for w, st in raw["starts"].items() if st == g]
        sel = np.isin(raw["walker"], ws)
        groups[g] = (jack(sel), ws) if sel.sum() >= 8 else (None, ws)
    rot = None
    if all(v[0] is not None for v in groups.values()):
        (fh, eh), nh = groups["hot"][0]
        (fn_, en), nn = groups[ordered][0]
        for key, label in (("s_zz", "S_zz"), ("chi0", "chi_m(q, 0)")):
            for q in qs:
                lim = tol * abs(full[key][q])
                d, sg = float(fh[key][q] - fn_[key][q]), float(np.hypot(eh[key][q], en[key][q]))
                rows.append({"test": "E2", "q": list(q), "quantity": label + " hot - " + ordered, "hot": float(fh[key][q]), "hot_err": float(eh[key][q]),
                             ordered: float(fn_[key][q]), ordered + "_err": float(en[key][q]), "diff": d, "sigma": sg, "limit": lim,
                             "outcome": read(d, sg, lim)})
        if has_x:  # reported, not read: the rotation-invariant estimator per start group and pooled
            rot = [{"q": list(q), **{f"{k}_{g}": float(f[k][q]) for g, f in (("hot", fh), (ordered, fn_), ("all", full)) for k in ("s_rot", "chi0_rot", "s_zz", "chi0")},
                    **{f"{k}_{g}_err": float(e[k][q]) for g, e in (("hot", eh), (ordered, en), ("all", err)) for k in ("s_rot", "chi0_rot")}} for q in qs]
    else:
        rows.append({"test": "E2", "outcome": "inconclusive", "note": "needs walkers of both starts", "starts": raw["starts"]})
    oc = [r["outcome"] for r in rows]
    if not usable:
        outcome = "inconclusive"  # not the registered statistics, or errors not trustworthy: nothing is read
    elif walkers_disagree or "fail" in oc:
        outcome = "fail"  # walkers of the run disagree beyond their errors, or a resolved E1 / E2 difference
    else:
        outcome = "inconclusive" if "inconclusive" in oc else "pass"
    if t0 is not None and not t0["pass"]:
        outcome = "fail"  # A13: a density-field run whose identities fail at machine level is not admitted
    res = {"run_dir": str(run_dir), "Lx": lx, "Ly": ly, "beta": beta, "L_tau": p["L_tau"], "starts": raw["starts"],
           "blocks": n_all, "bins_per_walker": [int((raw["walker"] == w).sum()) for w in np.unique(raw["walker"])],
           "tolerance_rel": tol, "band_sigmas": band, "fail_z": z_fail, "validity": valid, "usable": usable,
           "walkers_disagree": walkers_disagree, "rows": rows, "outcome": outcome,
           "field": p.get("hst", "HubbardSpinHirschHST"), "T0_identities": t0, "rotation_invariant_reported": rot}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=obsfile._json))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("reduce")
    a1.add_argument("run_dir", type=Path)
    a1.add_argument("--out", type=Path, required=True)
    a1.add_argument("--skip-bins", type=int, default=0)
    a1.add_argument("--rebin", type=int, default=1)
    a1.add_argument("--nbos", type=int, default=4)
    a1.add_argument("--nfer", type=int, default=8)
    a1.add_argument("--no-symmetrize", action="store_true")
    a1.add_argument("--gates", type=Path, default=None, help="registered gates file (default: ../gates.toml)")
    a2 = sub.add_parser("extrapolate")
    a2.add_argument("obs", type=Path, nargs="+")
    a2.add_argument("--out", type=Path, required=True)
    a2.add_argument("--gates", type=Path, default=None, help="registered gates file (default: ../gates.toml)")
    a2.add_argument("--pvalue-min", type=float, default=None, help="overrides the gates file")
    a3 = sub.add_parser("ergodicity")
    a3.add_argument("run_dir", type=Path)
    a3.add_argument("--out", type=Path, required=True)
    a3.add_argument("--skip-bins", type=int, default=0)
    a3.add_argument("--rebin", type=int, default=1)
    a3.add_argument("--gates", type=Path, default=None, help="registered gates file (default: ../gates.toml)")
    a = ap.parse_args()
    if a.cmd == "ergodicity":
        res = ergodicity(a.run_dir, a.out, a.skip_bins, a.rebin, a.gates)
        for r in res["rows"]:
            if "diff" in r:
                print(f"  {r['test']} {r['quantity']:22s} q {r['q']}: diff {r['diff']:+.4g} +- {r['sigma']:.2g}, limit {r['limit']:.3g}: {r['outcome']}")
            else:
                print(f"  {r['test']}: {r['outcome']} ({r.get('note')})")
        print(f"validity: {res['validity']}")
        print(f"OUTCOME: {res['outcome']} ({res['blocks']} blocks, starts {res['starts']}, fail z {res['fail_z']:.3f})")
    elif a.cmd == "reduce":
        res = reduce(a.run_dir, a.out, a.skip_bins, a.rebin, a.nbos, a.nfer, not a.no_symmetrize, a.gates)
        d, i = res["data"], res["info"]
        print(f"{i['n_walkers']} walkers, {i['n_blocks']} blocks, dtau {i['dtau']:.5f}, sign {i['mean_sign']:.4f}, "
              f"docc {d['docc']:.6f} +- {d['docc_err']:.6f}, quadrature rel. error chi {i['quadrature']['chi_m_max_rel']:.1e} "
              f"G {i['quadrature']['g_max_rel']:.1e}")
        for k, v in i["autocorrelation"].items():
            print(f"  {k}: error growth under binning {v['error_growth']:.2f}, walker variance ratio {v['walker_variance_ratio']:.2f}")
    else:
        res = extrapolate(a.obs, a.out, a.pvalue_min, a.gates)
        i = res["info"]
        print(f"extrapolated dtau^2 -> 0 from dtau = {i['dtau_runs']}; elements below p = {i['pvalue_min']}: {i['elements_below_pvalue_min']}; smallest p: {i['smallest_p']}")
