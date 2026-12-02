"""Common observable file of DGA2-1B step 1 (one HDF5 file per method, lattice, U and beta) and shared conventions.

Model: H = sum_k eps_k n_k + U sum_i n_up n_dn - mu N, eps_k = -2 t (cos kx + cos ky) on the Lx x Ly grid
k = 2 pi (ix / Lx, iy / Ly); half filling is mu = U / 2. All energies in units of t.

Datasets (arrays over the full grid are indexed [ix, iy, ...]):
  chi_m[ix, iy, m], chi_m_err       chi_m(q, i Omega_m), m = 0..M-1, Omega_m = 2 pi m / beta.
                                    chi_m = 2 int_0^beta dtau e^{i Omega tau} (1/N) <S_z(q, tau) S_z(-q, 0)>
                                          = chi_upup - chi_updn (DGAmore's magnetic channel; the U = 0 value is the
                                    one-spin bubble -(T/N) sum G G; the atom at large U gives beta / 2 at m = 0).
  sigma[ix, iy, n], sigma_err_re, sigma_err_im
                                    Sigma(k, i nu_n), n = 0..Nf-1, nu_n = (2 n + 1) pi / beta, Hartree term U n / 2
                                    included: Sigma = i nu + mu - eps_k - 1 / G with mu = U / 2 at half filling.
  g[ix, iy, n], g_err_re, g_err_im  G(k, i nu_n) (optional)
  docc, docc_err                    <n_up n_dn> per site
  density, density_err              <n> per site
  r[m-1, ix, iy], r_err             r_m(q) = chi_m(q, i Omega_m) / chi_m(q, 0), m = 1..M-1
  e_pole[m-1, ix, iy], e_pole_err   DGA2-M's single-pole energy E_m = Omega_m sqrt(r_m / (1 - r_m)) (nan outside 0 < r < 1)
  g_half[ix, iy], g_half_err        <c_k(beta/2) c+_k(0)> = -G(k, tau = beta/2) >= 0; R(k) = g_half / g0_half (gates.toml S2)
  e_spread[m-1], e_spread_err       std over q of ln E_m(q) on the momentum list `spread_q` (gates.toml F3), if a list
                                    was given; spread_q[p, 2] holds the list
  <name>_plateau                    DQMC only: sqrt(2 N2 / N) err(bin size 2b) / err(bin size b) - 1, signed (binning
                                    plateau, one-sided test: plateau_threshold.py)
  <name>_walker_p                   DQMC only: p-value of the walker-consistency F test (plateau_threshold.py)
  <name>_trotter_sys, <name>_fit_p  extrapolated DQMC only: see dqmc_post.py extrapolate
  zb_index[p, 2]                    grid indices of the zone-boundary path, from (pi, 0) towards (pi/2, pi/2):
                                    all grid points with qx + qy = pi and 0 <= qy <= qx.
Attributes: method ("dqmc", "ladder", "ed"), Lx, Ly, t, U, beta, mu, and a JSON string `info` (provenance, numerical
error estimates of the method: quadrature, Trotter, truncation).
"""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


def eps_k(lx: int, ly: int, t: float = 1.0) -> np.ndarray:
    kx = 2 * np.pi * np.arange(lx) / lx
    ky = 2 * np.pi * np.arange(ly) / ly
    return -2.0 * t * (np.cos(kx)[:, None] + np.cos(ky)[None, :])


def zone_boundary_path(lx: int, ly: int) -> np.ndarray:
    """Grid points with qx + qy = pi, 0 <= qy <= qx, ordered from (pi, 0)."""
    pts = []
    for iy in range(ly // 2 + 1):
        # qx = pi - qy  ->  ix / lx = 1/2 - iy / ly
        num = lx * (ly - 2 * iy)
        if num % (2 * ly) == 0:
            ix = num // (2 * ly)
            if ix * ly >= iy * lx and ix >= 0:
                pts.append((ix, iy))
    return np.array(pts, dtype=int).reshape(-1, 2)


def ratios(chi: np.ndarray) -> np.ndarray:
    """r[m-1, ix, iy] = chi[ix, iy, m] / chi[ix, iy, 0]."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.moveaxis(chi[..., 1:] / chi[..., :1], -1, 0)


def pole_energy(r: np.ndarray, beta: float) -> np.ndarray:
    """E_m = Omega_m sqrt(r_m / (1 - r_m)) for r[m-1, ...]; nan where the rule has no solution."""
    om = 2 * np.pi * np.arange(1, r.shape[0] + 1) / beta
    om = om.reshape((-1,) + (1,) * (r.ndim - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        x = r / (1.0 - r)
        return np.where((r > 0) & (r < 1), om * np.sqrt(np.where(x > 0, x, np.nan)), np.nan)


def spread_ln_e(e_pole: np.ndarray, qlist) -> np.ndarray:
    """std over the momenta of `qlist` of ln E_m(q), per m (population form); nan if E_m is undefined at one of them."""
    q = np.asarray(qlist, dtype=int).reshape(-1, 2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.std(np.log(e_pole[:, q[:, 0], q[:, 1]]), axis=1)


def derived(chi: np.ndarray, beta: float, spread_q=None) -> dict:
    r = ratios(chi)
    out = {"r": r, "e_pole": pole_energy(r, beta)}
    if spread_q is not None and len(spread_q):
        out["e_spread"] = spread_ln_e(out["e_pole"], spread_q)
    return out


def g0_half(lx: int, ly: int, beta: float) -> np.ndarray:
    """<c_k(beta/2) c+_k> of the U = 0 lattice at half filling: 1 / (2 cosh(beta eps_k / 2))."""
    return 0.5 / np.cosh(0.5 * beta * eps_k(lx, ly))


def iteration_autocorrelation(gates: dict, beta: float, mixing: float, series: str | None = None) -> tuple[float, float]:
    """Autocorrelation of a DMFT iteration series under the linear model of amendment A14: the loop's input
    x_{n+1} = m x_n + (1 - m) y_n with the raw solver output y_n = J x_n + e_n (m: the old share of the linear mixing,
    w2dynamics `mixing`; J: the registered contraction of the DMFT map at that beta; e: the solver's sampling noise).
    The input is AR(1) with rho = m + (1 - m) J. The stored iterations (w2dynamics `siw`, `occ`) are the raw output
    (amendment A17), which is ARMA(1, 1): r(k) = r1 rho^(k - 1) for k >= 1, with
    r1 = [J^2 rho V + J (1 - m)] / [J^2 V + 1], V = (1 - m)^2 / (1 - rho^2); at m = 0 r1 = rho (AR(1)).
    Returns (rho, r1). series: "output" (the stored iterations) or "input" (r1 = rho); by default "output" when the
    gates file registers [ladder.A17] iteration_series = "raw_output", else "input" (A14 as first registered)."""
    if series is None:
        series = "output" if gates["ladder"].get("A17", {}).get("iteration_series") == "raw_output" else "input"
    tab = gates["ladder"]["A14"]["map_contraction"]
    key = min(tab, key=lambda k: abs(float(k) - beta))
    assert abs(float(key) - beta) < 1e-6, f"no registered DMFT contraction at beta t = {beta}"
    j, m = float(tab[key]), float(mixing)
    assert 0.0 <= m < 1.0 and 0.0 <= j < 1.0, (m, j)
    rho = m + (1.0 - m) * j
    if series == "input" or m == 0.0:
        return rho, rho
    assert series == "output", series
    v = (1.0 - m) ** 2 / (1.0 - rho ** 2)
    return rho, float((j * j * rho * v + j * (1.0 - m)) / (j * j * v + 1.0))


def _acf(n: int, rho: float, r1: float) -> np.ndarray:
    """r(0..n-1) = 1, r1, r1 rho, r1 rho^2, ..."""
    k = np.arange(n)
    return np.where(k == 0, 1.0, r1 * rho ** np.maximum(k - 1, 0))


def ar1_series(x, rho: float, r1: float | None = None) -> dict:
    """Amendments A14, A17: autocorrelation-corrected statistics of an iteration series x (n >= 3 values), modelled as
    stationary with autocorrelation r(k) = r1 rho^(k - 1) (r1 = rho, the default: AR(1); iteration_autocorrelation gives
    both). tau_int = 1/2 + r1 / (1 - rho). sigma_x: stationary standard deviation, the sample variance divided by its
    expectation factor 1 - 2/(n(n-1)) sum_k (n - k) r(k) (the error of one iteration); sigma_mean: error of the mean,
    sigma_x^2/n [1 + 2 sum_k (1 - k/n) r(k)]; D1's slope b (least squares in the iteration index) with
    Var(b) = sigma_x^2 sum_ij t_i t_j r(|i-j|) / (sum t^2)^2, t centred. D1's p-value is two-sided for T = b / sqrt(Var(b))
    against T's own null distribution for a stationary Gaussian series with this autocorrelation and n, simulated with a
    fixed seed (sigma_x is estimated from the same n values, so T is not Student t; the simulation makes the rate exact).
    A series with no spread is untestable: T and p are NaN."""
    x = np.asarray(x, float)
    n = len(x)
    r1 = rho if r1 is None else float(r1)
    assert n >= 3 and 0.0 <= rho < 1.0 and abs(r1) < 1.0, (n, rho, r1)
    r = _acf(n, rho, r1)
    k = np.arange(1, n)
    c_var = 1.0 - 2.0 / (n * (n - 1)) * np.sum((n - k) * r[1:])
    sx2 = float(np.var(x, ddof=1) / c_var)
    f_mean = 1.0 + 2.0 * np.sum((1.0 - k / n) * r[1:])
    tt = np.arange(n) - (n - 1) / 2.0
    b = float(np.sum(tt * x) / np.sum(tt ** 2))
    cov = r[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
    vb = sx2 * float(tt @ cov @ tt) / float(np.sum(tt ** 2)) ** 2
    if vb > 0:
        tstat = b / np.sqrt(vb)
        tnull = _ar1_null_t(n, rho, r1)
        pval = float((np.sum(np.abs(tnull) >= abs(tstat)) + 1) / (len(tnull) + 1))
    else:  # no spread: a loop repeating one value cannot be tested (p NaN, which no p >= threshold passes)
        tstat, pval = float("nan"), float("nan")
    return {"n": n, "rho": rho, "r1": r1, "tau_int": 0.5 + r1 / (1.0 - rho), "mean": float(x.mean()),
            "sigma_x": float(np.sqrt(sx2)), "sigma_mean": float(np.sqrt(sx2 * f_mean / n)), "slope": b,
            "slope_err": float(np.sqrt(vb)), "t": float(tstat), "p": pval, "var_factor": float(c_var)}


_AR1_NULL: dict = {}


def _ar1_null_t(n: int, rho: float, r1: float | None = None, samples: int = 200_000) -> np.ndarray:
    """Null distribution of ar1_series' slope statistic T for stationary Gaussian series with autocorrelation
    r1 rho^(k - 1) (fixed seed, cached). AR(1) (r1 = rho) by the recursion; otherwise by the Cholesky factor of the
    Toeplitz correlation matrix."""
    r1 = rho if r1 is None else float(r1)
    key = (n, round(rho, 12), round(r1, 12), samples)
    if key not in _AR1_NULL:
        rng = np.random.default_rng(20261201)
        e = rng.normal(size=(samples, n))
        r = _acf(n, rho, r1)
        cov = r[np.abs(np.subtract.outer(np.arange(n), np.arange(n)))]
        if r1 == rho:
            y = np.empty((samples, n))
            y[:, 0] = e[:, 0]
            for j in range(1, n):
                y[:, j] = rho * y[:, j - 1] + np.sqrt(1.0 - rho ** 2) * e[:, j]
        else:
            y = e @ np.linalg.cholesky(cov).T
        k = np.arange(1, n)
        c_var = 1.0 - 2.0 / (n * (n - 1)) * np.sum((n - k) * r[1:])
        tt = np.arange(n) - (n - 1) / 2.0
        b = y @ tt / np.sum(tt ** 2)
        vb = np.var(y, axis=1, ddof=1) / c_var * float(tt @ cov @ tt) / float(np.sum(tt ** 2)) ** 2
        _AR1_NULL[key] = b / np.sqrt(vb)
    return _AR1_NULL[key]


def load_gates(path: str | Path | None = None) -> dict | None:
    """The registered gates file (TOML); default: gates.toml of the unit folder. None if there is none."""
    import tomllib

    path = Path(path) if path else Path(__file__).resolve().parent.parent / "gates.toml"
    return tomllib.loads(path.read_text()) if path.exists() else None


def gate_list(gates: dict | None, section: str, name: str, key: str, lx: int, ly: int):
    """Momentum list of a gate for an L x L lattice, or None if the file registers none for this lattice."""
    if gates is None or lx != ly:
        return None
    lst = gates.get(section, {}).get(name, {}).get(key, {}).get(str(lx))
    return None if lst is None else [tuple(int(x) for x in p) for p in lst]


def spread_q_list(gates: dict | None, lx: int, ly: int):
    """F3's list: the G1 momenta without (pi, pi)."""
    lst = gate_list(gates, "gates", "G1_chi_m", "q", lx, ly)
    return None if lst is None else [p for p in lst if p != (lx // 2, ly // 2)]


def write_obs(path: str | Path, *, method: str, lx: int, ly: int, u: float, beta: float, data: dict, info: dict,
              t: float = 1.0, mu: float | None = None) -> None:
    """data: chi_m, sigma, docc, density (+ optional g) and their *_err entries; r, e_pole and zb_index are added here
    unless given (jackknifed values and errors of r and e_pole take precedence when the caller supplies them)."""
    data = {k: v for k, v in data.items() if v is not None}
    if "r" not in data:
        data.update(derived(np.asarray(data["chi_m"]), beta))
    data["zb_index"] = zone_boundary_path(lx, ly)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with h5py.File(tmp, "w") as f:
        for k, v in dict(method=method, Lx=lx, Ly=ly, t=t, U=u, beta=beta, mu=0.5 * u if mu is None else mu).items():
            f.attrs[k] = v
        f.attrs["info"] = json.dumps(info, default=_json)
        for k, v in data.items():
            f.create_dataset(k, data=np.asarray(v))
    tmp.replace(path)


def read_obs(path: str | Path) -> dict:
    out = {}
    with h5py.File(path, "r") as f:
        for k, v in f.attrs.items():
            out[k] = json.loads(v) if k == "info" else (v.item() if hasattr(v, "item") else v)
        if isinstance(out.get("method"), bytes):
            out["method"] = out["method"].decode()
        for k in f:
            out[k] = f[k][()]
    return out


def _json(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, complex):
        return [o.real, o.imag]
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


# quantities of a ladder file whose error takes the box and shell differences: (dataset, error dataset, part)
LADDER_ERR = (("chi_m", "chi_m_err", None), ("r", "r_err", None), ("e_pole", "e_pole_err", None), ("docc", "docc_err", None),
              ("g_half", "g_half_err", None), ("sigma", "sigma_err_re", "real"), ("sigma", "sigma_err_im", "imag"),
              ("sigma_box", "sigma_box_err_im", "imag"))


def _ladder_identity(o: dict) -> dict:
    """What a ladder file says about its DMFT input and settings: the loop it used (a copied dmft_file, or its own),
    how that loop started, its box and seed."""
    c, dm = (o.get("info") or {}).get("config") or {}, (o.get("info") or {}).get("dmft") or {}
    src = c.get("dmft_file") or ("own loop of " + str(c.get("work")))
    return {"dmft_source": src, "start": dm.get("start"), "start_beta": dm.get("start_beta"), "box": c.get("box"),
            "seed": c.get("seed")}


_FREE = {"seed", "tag", "out", "work_root", "work", "box", "dmft_file", "dmft_readold", "dmft_seed", "stop_after"}


def partner_checks(main: dict, others: dict) -> tuple[dict, dict]:
    """Each partner must differ from `main` in its role only: the box partner in niw_core / niv_core and the shell
    partner in niv_shell, both on the same DMFT loop file; the loop partner on a different converged loop that started
    the same way in beta (start_beta), with the same box. All other settings equal (the seed may differ)."""
    mi, cm = _ladder_identity(main), (main.get("info") or {}).get("config") or {}
    ids, ok = {}, {}
    for label, o in others.items():
        oi, co = _ladder_identity(o), (o.get("info") or {}).get("config") or {}
        ids[label] = oi
        same_rest = all(cm.get(k) == co.get(k) for k in set(cm) | set(co) if k not in _FREE)
        bm, bo = list(mi["box"] or []), list(oi["box"] or [])
        if label == "box":
            ok[label] = bool(same_rest and len(bm) == 3 == len(bo) and bm[2] == bo[2] and bm[:2] != bo[:2]
                             and oi["dmft_source"] == mi["dmft_source"])
        elif label == "shell":
            ok[label] = bool(same_rest and len(bm) == 3 == len(bo) and bm[:2] == bo[:2] and bm[2] != bo[2]
                             and oi["dmft_source"] == mi["dmft_source"])
        else:
            ok[label] = bool(same_rest and bm == bo and oi["dmft_source"] != mi["dmft_source"]
                             and oi["start_beta"] == mi["start_beta"] and oi["start"] is not None and mi["start"] is not None)
    return ids, ok


def combine(main: str | Path, out: str | Path, box: str | Path | None = None, shell: str | Path | None = None,
            loop: str | Path | None = None) -> dict:
    """The registered ladder error sqrt(sigma_jackknife^2 + delta_box^2 + delta_shell^2 + delta_loop^2): `main` is the
    run with the largest box and shell, `box` (`shell`) a run that differs from it in the box (shell) only, the second
    largest setting, and `loop` a run that differs from it only in its converged DMFT loop, an independent one on the
    same branch (amendment A12: the loop's noise is common to all replicas of a run, so their jackknife cannot see it).
    Values are those of `main`; the differences are written as <error dataset>_delta_box / _delta_shell / _delta_loop."""
    a = read_obs(main)
    others = {k: read_obs(p) for k, p in (("box", box), ("shell", shell), ("loop", loop)) if p}
    data = {k: v for k, v in a.items() if isinstance(v, np.ndarray) or k in ("docc", "density", "docc_err", "density_err")}
    for name, ename, part in LADDER_ERR:
        if name not in a or ename not in a:
            continue
        tot = np.asarray(a[ename], float) ** 2
        if ename == "sigma_box_err_im":  # beyond a smaller partner box the deltas are unknown; F1 falls back on this
            data[ename + "_jackknife"] = np.asarray(a[ename], float)
        for label, o in others.items():
            for k in ("Lx", "Ly", "U", "beta"):
                assert o[k] == a[k], f"{label} run differs in {k}"
            x, y = np.asarray(a[name]), np.asarray(o[name])
            n = min(x.shape[-1], y.shape[-1]) if name == "sigma_box" else None  # boxes differ in length
            d = (x[..., :n] - y[..., :n]) if n else (x - y)
            d = np.abs(getattr(d, part) if part else d)
            if n:
                d = np.concatenate([d, np.full(x.shape[:-1] + (x.shape[-1] - n,), np.nan)], axis=-1)
            data[f"{ename}_delta_{label}"] = d
            tot = tot + d**2
        data[ename] = np.sqrt(tot)
    info = dict(a["info"])
    info["error_is"] = "sqrt(jackknife^2 + " + " + ".join(f"delta_{k}^2" for k in others) + ")" if others else "jackknife"
    info["error_sources"] = {"main": str(main), "box": str(box) if box else None, "shell": str(shell) if shell else None,
                             "loop": str(loop) if loop else None}
    info["error_partners"], info["partner_checks"] = partner_checks(a, others)
    for label, ok in info["partner_checks"].items():
        if not ok:
            print(f"combine: the {label} partner is not what A12 / the registered error needs: {info['error_partners'][label]}")
    write_obs(out, method=a["method"], lx=a["Lx"], ly=a["Ly"], u=a["U"], beta=a["beta"], data=data, info=info, t=a["t"], mu=a["mu"])
    return data


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="obsfile.py combine: ladder error from the box, shell and DMFT-loop differences")
    ap.add_argument("cmd", choices=("combine",))
    ap.add_argument("--main", required=True)
    ap.add_argument("--box", default=None)
    ap.add_argument("--shell", default=None)
    ap.add_argument("--loop", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    combine(a.main, a.out, a.box, a.shell, a.loop)
    print(f"wrote {a.out}")
