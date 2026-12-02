#!/usr/bin/env python3
"""Mechanical application of the registered gates (../gates.toml) to two observable files (obsfile.py).

  compare.py --reference REF.h5 --test TEST.h5 [--mode gate | v1] [--gates gates.toml] [--out verdict.json]

This script holds no threshold: every number comes from the gates file, and a missing entry is a config error
(exit 64). Both files must be on the same lattice, U and beta.

--mode gate (default): TEST (ladder) against REF (DQMC, or ED for the tiny-torus V2).
  G1  chi_m(q, i Omega_m)            |test - ref| <= tolerance_rel |ref|      q and m lists of the file
  G2  E_m(q)                         relative; per q the gated m is the one with the smallest relative error of E_m
                                     in the DQMC file (the other m are evaluated and reported, not gated); without a
                                     DQMC file (ladder against ED) every m is gated. Read through r (amendment A11):
                                     each file's r +- 2 sigma_r is mapped through E(r), r clipped to [0, 1), and the
                                     one-sided half-widths are added in quadrature into the band of d
  G3  double occupancy               relative
  G4  Im Sigma(k, i nu_0)            absolute
  S1  Im Sigma(k, i nu_0) relative; S2  R(k) = g_half / g0_half absolute, and the gapped / metallic verdicts must agree
  Three-way reading ([reading], amendment A5): d = test - ref, sigma = sqrt(sigma_ref^2 + sigma_test^2) (1 sigma, so
  +-2 sigma is the 95% band). pass if |d| + 2 sigma <= limit and sigma <= limit / 3; miss if |d| - 2 sigma > limit
  (resolved, whatever sigma); otherwise "protocol_failed". An element whose DQMC binning-plateau growth
  (<name>_plateau) exceeds the registered one-sided threshold (plateau_threshold.py; [dqmc.binning_plateau]) reads
  "protocol_failed" whatever d. So does every element when the DQMC walker-consistency test fails ([dqmc.walker_test]).
  Error of an element = sqrt(statistical^2 + quadrature^2 + Trotter systematic^2) from the datasets of its file.
  Flags on TEST: F1 at the irreducible momenta (amendment A16: Im Sigma(k, i nu_n) > c sigma for n = 0 .. F1_n_max at
  every irreducible k; chi_m + c sigma <= 0 for m = 0 .. F1_m_max ([flags.A16]); q = 0 is left out of the chi tests because
  chi_m(0, i Omega_m != 0) = 0 by conservation; c is the one-sided Student t quantile with replicas - 1 degrees of
  freedom at Sidak level over these tests, amendment A10; the r_m range and monotonicity of A7 are reported, not
  flagged), F2 (read from the ladder file:
  no finite lambda, or chi_m(q, 0) <= 0 somewhere), F3 (per m: spread of ln E_m over G1's list without (pi, pi) below
  a third of the reference's while the reference's exceeds 3 sigma; raised if true for any m; evaluated only when the
  DQMC protocol and walker test pass and e_spread passes the plateau test).
  The DQMC protocol numbers of [dqmc] (walkers, bins, blocks, thermalization, dG at the end, completeness, walker
  consistency) are checked against the DQMC file's provenance; the ladder protocol of [ladder.protocol] (D1-D4, D3 at
  the Sidak Student t bound, replicas, the per-replica final DMFT iteration, box and shell errors, cooling start at the
  largest beta) against the ladder file's.
  Outcome (amendment A11): "protocol_failed" if the ladder protocol fails; else "miss" if F1 or F2 is raised (ladder
  results that need no reference); else "protocol_failed" if the DQMC protocol or walker test fails; else "miss" if a
  gated element of G1-G4 misses or F3 is raised; else "protocol_failed" if an element fails; else "pass".
  Supplementary gates are reported and do not decide. Exit code 0 / 1 / 2.

--mode v1: TEST (DQMC) against REF (thermal ED): every G1-G4 element must satisfy |DQMC - ED| <= 3 sigma_DQMC and
  <= tolerance / 3 ([ed] V1); G4 takes S1's relative tolerance (amendment A1). Element reading (amendments A5, A10):
  pass if both hold; fail if |d| > z sigma, z the two-sided normal quantile at Sidak level over the V1 family (a
  resolved pipeline bias); otherwise "protocol_failed". Plateau and walker tests as in gate mode. Outcome:
  protocol_failed if the DQMC protocol or walker test fails, else fail / protocol_failed / pass (exit 1 / 2 / 0).

Lattices without a momentum list in the gates file (the tori): G1 uses every grid momentum with |qx| + |qy| >= pi
in the irreducible part (0 <= ix <= Lx/2, 0 <= iy <= Ly/2, and iy <= ix on a square lattice); G2, G4, S1 and S2 use
those with |qx| + |qy| = pi. The verdict says which lists were used.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from scipy.stats import t as t_dist

import obsfile
from plateau_threshold import threshold as plateau_threshold
from plateau_threshold import walker_cut

# quantity -> (dataset, error dataset, quadrature dataset, Trotter-systematic dataset, plateau dataset, walker-p dataset)
SETS = {
    "chi_m": ("chi_m", "chi_m_err", "chi_m_quad", "chi_m_trotter_sys", "chi_m_plateau", "chi_m_walker_p"),
    "e_pole": ("e_pole", "e_pole_err", None, "e_pole_trotter_sys", "e_pole_plateau", "e_pole_walker_p"),
    "r": ("r", "r_err", None, "r_trotter_sys", "r_plateau", "r_walker_p"),
    "e_spread": ("e_spread", "e_spread_err", None, "e_spread_trotter_sys", "e_spread_plateau", "e_spread_walker_p"),
    "docc": ("docc", "docc_err", None, "docc_trotter_sys", "docc_plateau", "docc_walker_p"),
    "sigma_im": ("sigma", "sigma_err_im", "sigma_quad", "sigma_trotter_sys_im", "sigma_plateau", "sigma_walker_p"),
    "R": ("g_half", "g_half_err", None, "g_half_trotter_sys", "g_half_plateau", "g_half_walker_p"),
}


class ConfigError(ValueError):
    pass


def need(d: dict, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d or d[k] is None:
            raise ConfigError("gates file has no " + ".".join(keys))
        d = d[k]
    return d


def fallback_points(lx: int, ly: int, boundary_only: bool) -> list[tuple[int, int]]:
    pts = []
    for ix in range(lx // 2 + 1):
        for iy in range(ly // 2 + 1):
            if lx == ly and iy > ix:
                continue
            s = 2 * ix * ly + 2 * iy * lx  # (|qx| + |qy|) / pi * lx * ly
            if (s == lx * ly) if boundary_only else (s >= lx * ly):
                pts.append((ix, iy))
    return pts


def points(gates: dict, section: str, name: str, key: str, lx: int, ly: int, boundary_only: bool):
    lst = obsfile.gate_list(gates, section, name, key, lx, ly)
    return (lst, "registered") if lst is not None else (fallback_points(lx, ly, boundary_only), "fallback")


def element(o: dict, quantity: str, pos, g0=None) -> dict:
    """Value, total numerical error and binning-plateau number of one element."""
    name, ename, qname, sname, pname, wname = SETS[quantity]

    def get(key, default=0.0):
        if key is None or key not in o:
            return default
        a = np.asarray(o[key])
        v = a[pos] if a.ndim else a[()]
        return float(np.abs(v)) if np.isfinite(v) else float("nan")

    a = np.asarray(o[name])
    v = a[pos] if a.ndim else a[()]
    val = float(np.imag(v)) if quantity == "sigma_im" else float(np.real(v))
    stat, quad, trot = get(ename, float("nan") if o["method"] != "ed" else 0.0), get(qname), get(sname)
    quad = 0.0 if np.isnan(quad) else quad
    scale = 1.0
    if quantity == "R":
        scale = 1.0 / g0[pos]
    return {"value": val * scale, "error": float(np.sqrt(stat**2 + quad**2 + trot**2)) * scale,
            "statistical": stat * scale, "quadrature": quad * scale, "trotter_systematic": trot * scale,
            "plateau": raw(o, pname, pos), "walker_p": raw(o, wname, pos)}


def raw(o: dict, key: str, pos):
    """Signed value of a diagnostic dataset at one element (None if the file has none, nan stays nan)."""
    if key not in o:
        return None
    a = np.asarray(o[key])
    return float(np.real(a[pos] if a.ndim else a[()]))


def pos_of(quantity: str, q, idx):
    if quantity == "docc":
        return ()
    if quantity in ("e_pole", "r"):
        return (idx - 1, q[0], q[1])
    if quantity == "e_spread":
        return (idx - 1,)
    if quantity == "R":
        return (q[0], q[1])
    return (q[0], q[1], idx)


def e_of_r(r: float, m: int, beta: float) -> float:
    """E_m = Omega_m sqrt(r / (1 - r)) with r clipped to [0, 1]: 0 for r <= 0, inf for r >= 1 (amendment A11)."""
    if not np.isfinite(r):
        return float("nan")
    r = min(max(r, 0.0), 1.0)
    return float("inf") if r >= 1.0 else float(2 * np.pi * m / beta * np.sqrt(r / (1.0 - r)))


def g2_band_row(pt, m: int, ref: dict, test: dict, tol: float, band: float, frac: float, ptol: float) -> dict:
    """G2 in gate mode (amendment A11): each file's band r +- 2 sigma_r is mapped through the monotone E(r) (r clipped
    to [0, 1]: E = 0 at r <= 0, inf at r >= 1). With both central E finite, the one-sided half-widths of
    d = E_test - E_ref are added in quadrature (test low with reference high, and the reverse); with a central r >= 1
    the band is the plain interval [E_t,lo - E_r,hi, E_t,hi - E_r,lo]. The three-way reading is applied to that band; its
    larger half-width / 2 is the 1-sigma of the noise rule. The reference element must be usable first: finite, with a
    positive limit (E_ref > 0) and r_ref + 2 sigma > 0 (chi(i Omega_m) > 0 for a positive spectrum), else
    "protocol_failed"; a ladder without r reads "miss"."""
    pos = pos_of("r", pt, m)
    rr, rt = element(ref, "r", pos), element(test, "r", pos)
    E = lambda x: e_of_r(x, m, ref["beta"])
    er, et = E(rr["value"]), E(rt["value"])
    a_r, b_r = E(rr["value"] - band * rr["error"]), E(rr["value"] + band * rr["error"])
    a_t, b_t = E(rt["value"] - band * rt["error"]), E(rt["value"] + band * rt["error"])
    with np.errstate(invalid="ignore"):
        d = et - er
        if np.isfinite(er) and np.isfinite(et):
            w_lo, w_hi = float(np.hypot(et - a_t, b_r - er)), float(np.hypot(b_t - et, er - a_r))
            lower, upper = d - w_lo, d + w_hi
        else:
            lower, upper = a_t - b_r, b_t - a_r
            w_lo, w_hi = d - lower, upper - d
    limit = tol * abs(er)
    sig = max(w_lo, w_hi) / band if np.isfinite([w_lo, w_hi]).all() else float("inf")
    rough = any(x is not None and not (x <= ptol) for x in (rr["plateau"], rt["plateau"]))  # NaN: rough
    row = {"q": list(pt), "index": m, "ref": er, "ref_error": 0.5 * (b_r - a_r) / band, "test": et,
           "test_error": 0.5 * (b_t - a_t) / band, "diff": d, "limit": limit, "band_2sigma": [lower, upper],
           "r_ref": rr["value"], "r_ref_error": rr["error"], "r_test": rt["value"], "r_test_error": rt["error"],
           "ref_plateau": rr["plateau"], "test_plateau": rt["plateau"], "ref_walker_p": rr["walker_p"],
           "test_walker_p": rt["walker_p"], "plateau_violated": bool(rough), "plateau_threshold": ptol, "gated": True,
           "sigma_combined": sig}
    ref_ok = bool(np.isfinite(er) and np.isfinite(rr["error"]) and limit > 0 and rr["value"] + band * rr["error"] > 0)
    if rough or not ref_ok:
        row["outcome"] = "protocol_failed"
    elif not np.isfinite(rt["value"]):
        row["outcome"] = "miss"  # the ladder gave no r
    elif not np.isfinite(rt["error"]) or np.isnan(lower) or np.isnan(upper):
        row["outcome"] = "protocol_failed"
    elif lower >= -limit and upper <= limit and sig <= frac * limit:
        row["outcome"] = "pass"
    elif lower > limit or upper < -limit:
        row["outcome"] = "miss"
    else:
        row["outcome"] = "protocol_failed"
    row["noise_rule_violated"] = bool(not sig <= frac * limit)
    return row


def gate_elements(spec: dict, ref: dict, test: dict, cfg: dict, mode: str) -> list[dict]:
    q, kind, tol = spec["quantity"], spec["kind"], spec["tolerance"]
    g0 = obsfile.g0_half(ref["Lx"], ref["Ly"], ref["beta"]) if q == "R" else None
    frac, ptol, band = cfg["noise_fraction"], cfg["plateau_threshold"], cfg["band_sigmas"]
    rows = []
    for pt in spec["points"]:
        for idx in spec["indices"]:
            if q == "e_pole" and mode == "gate":
                rows.append(g2_band_row(pt, idx, ref, test, tol, band, frac, ptol))
                continue
            pos = pos_of(q, pt, idx)
            r, t = element(ref, q, pos, g0), element(test, q, pos, g0)
            limit = tol * abs(r["value"]) if kind == "relative" else tol
            diff = t["value"] - r["value"]
            row = {"q": list(pt) if pt is not None else None, "index": idx, "ref": r["value"], "ref_error": r["error"],
                   "test": t["value"], "test_error": t["error"], "diff": diff, "limit": limit,
                   "ref_plateau": r["plateau"], "test_plateau": t["plateau"], "gated": True}
            fin = np.isfinite([r["value"], t["value"]]).all()
            rough = any(p is not None and not (p <= ptol) for p in (r["plateau"], t["plateau"]))  # NaN: rough
            row.update({"ref_walker_p": r["walker_p"], "test_walker_p": t["walker_p"], "plateau_violated": bool(rough),
                        "plateau_threshold": ptol})
            if mode == "v1":
                c_sigma = bool(fin and abs(diff) <= 3.0 * t["error"])
                c_gate = bool(fin and abs(diff) <= limit / 3.0)
                resolved = bool(fin and abs(diff) > cfg["v1_fail_z"] * t["error"])  # amendment A10: Sidak over the V1 family
                outcome = "pass" if (c_sigma and c_gate) else ("fail" if resolved else "protocol_failed")
                row.update({"within_3_sigma": c_sigma, "within_gate_third": c_gate, "pull": diff / t["error"] if t["error"] > 0 else None,
                            "outcome": "protocol_failed" if rough else outcome})  # A3: whatever d
            else:
                sig = float(np.hypot(r["error"], t["error"]))
                row["sigma_combined"] = sig
                if rough or not (np.isfinite(r["value"]) and np.isfinite(r["error"])):
                    row["outcome"] = "protocol_failed"  # the reference element is not reliable, whatever the test gives
                elif not np.isfinite(t["value"]):
                    row["outcome"] = "miss"  # the ladder gave no value (also raised by F1)
                elif not np.isfinite(sig):
                    row["outcome"] = "protocol_failed"
                elif abs(diff) + band * sig <= limit and sig <= frac * limit:
                    row["outcome"] = "pass"
                elif abs(diff) - band * sig > limit:
                    row["outcome"] = "miss"
                else:
                    row["outcome"] = "protocol_failed"
                row["noise_rule_violated"] = bool(not sig <= frac * limit)
            rows.append(row)
    return rows


def select_gate_m(rows: list[dict], dq: dict | None, which: str) -> None:
    """G2: per q keep as gated the m with the smallest relative error of E_m in the DQMC file."""
    if dq is None:
        return
    for pt in {tuple(r["q"]) for r in rows}:
        mine = [r for r in rows if tuple(r["q"]) == pt]
        rel = []
        for r in mine:
            e = element(dq, "e_pole", pos_of("e_pole", pt, r["index"]))
            rel.append(e["error"] / abs(e["value"]) if np.isfinite(e["value"]) and e["value"] != 0 and np.isfinite(e["error"]) else np.inf)
        best = int(np.argmin(rel))
        for i, r in enumerate(mine):
            r["gated"] = i == best
            r["dqmc_rel_error_E"] = rel[i] if np.isfinite(rel[i]) else None


def summarize(name: str, spec: dict, rows: list[dict], mode: str) -> dict:
    gated = [r for r in rows if r["gated"]]
    oc = [r["outcome"] for r in gated]
    bad = "fail" if mode == "v1" else "miss"
    outcome = bad if bad in oc else ("protocol_failed" if "protocol_failed" in oc else ("pass" if oc else "empty"))
    fin = [r for r in gated if np.isfinite(r["diff"]) and r["limit"] > 0]
    worst = max(fin, key=lambda r: abs(r["diff"]) / r["limit"]) if fin else None
    return {"name": name, "quantity": spec["quantity"], "kind": spec["kind"], "tolerance": spec["tolerance"],
            "momenta": spec["points_source"], "decides": spec["decides"], "outcome": outcome, "n_gated": len(gated),
            "counts": {k: oc.count(k) for k in sorted(set(oc))}, "worst": worst, "elements": rows}


def build_specs(gates: dict, lx: int, ly: int, mode: str = "gate") -> dict:
    specs = {}
    g1 = need(gates, "gates", "G1_chi_m")
    pts, src = points(gates, "gates", "G1_chi_m", "q", lx, ly, False)
    specs["G1_chi_m"] = dict(quantity="chi_m", kind="relative", tolerance=need(g1, "tolerance_rel"), points=pts,
                             indices=need(g1, "m"), points_source=src, decides=True)
    g2 = need(gates, "gates", "G2_single_pole_E")
    pts, src = points(gates, "gates", "G2_single_pole_E", "q", lx, ly, True)
    specs["G2_single_pole_E"] = dict(quantity="e_pole", kind="relative", tolerance=need(g2, "tolerance_rel"), points=pts,
                                     indices=need(g2, "m"), points_source=src, decides=True)
    specs["G3_double_occupancy"] = dict(quantity="docc", kind="relative", tolerance=need(gates, "gates", "G3_double_occupancy", "tolerance_rel"),
                                        points=[None], indices=[None], points_source="scalar", decides=True)
    g4 = need(gates, "gates", "G4_im_sigma")
    pts, src = points(gates, "gates", "G4_im_sigma", "k", lx, ly, True)
    specs["G4_im_sigma"] = dict(quantity="sigma_im", kind="absolute", tolerance=need(g4, "tolerance_abs"), points=pts,
                                indices=need(g4, "n"), points_source=src, decides=True)
    if mode == "v1" and need(gates, "ed").get("V1_im_sigma") == "S1_relative":  # amendment A1
        specs["G4_im_sigma"].update(kind="relative", tolerance=need(gates, "supplementary", "S1_im_sigma_rel", "tolerance_rel"))
    sup = gates.get("supplementary", {})
    if "S1_im_sigma_rel" in sup:
        pts, src = points(gates, "supplementary", "S1_im_sigma_rel", "k", lx, ly, True)
        specs["S1_im_sigma_rel"] = dict(quantity="sigma_im", kind="relative", tolerance=need(sup, "S1_im_sigma_rel", "tolerance_rel"),
                                        points=pts, indices=[0], points_source=src, decides=False)
    if "S2_gap_ratio" in sup:
        pts, src = points(gates, "supplementary", "S2_gap_ratio", "k", lx, ly, True)
        specs["S2_gap_ratio"] = dict(quantity="R", kind="absolute", tolerance=need(sup, "S2_gap_ratio", "tolerance_abs"),
                                     points=pts, indices=[None], points_source=src, decides=False)
    return specs


def verdict_s2(rows: list[dict]) -> None:
    """DGA2-M precondition (a), as written in the gates file: gapped R <= 0.10, metallic R >= 0.30."""
    cls = lambda x: "gapped" if x <= 0.10 else ("metallic" if x >= 0.30 else "intermediate")
    for r in rows:
        if np.isfinite([r["ref"], r["test"]]).all():
            r["ref_verdict"], r["test_verdict"] = cls(r["ref"]), cls(r["test"])
            r["verdicts_agree"] = r["ref_verdict"] == r["test_verdict"]


def replicas_of(o: dict):
    """Number of ladder replicas behind a file's jackknife errors (None if not a ladder file or not recorded)."""
    info = o.get("info", {})
    li = (info.get("dmft") or {}).get("ladder_input") or info.get("ladder_input") or {}
    return li.get("replicas") or (info.get("config") or {}).get("n_replicas")


def irreducible(lx: int, ly: int) -> np.ndarray:
    """Mask of the irreducible grid momenta: 0 <= ix <= Lx/2, 0 <= iy <= Ly/2 (and iy <= ix on a square grid)."""
    m = np.zeros((lx, ly), bool)
    for ix in range(lx // 2 + 1):
        for iy in range(ly // 2 + 1):
            m[ix, iy] = not (lx == ly and iy > ix)
    return m


def flags(gates: dict, ref: dict, test: dict, f3_ok: tuple[bool, str] = (True, "")) -> dict:
    lx, ly = test["Lx"], test["Ly"]
    out = {}
    # F1 (amendment A10): one-sided tests at the irreducible momenta, each at the critical value c of a Student t with
    # (replicas - 1) degrees of freedom, Sidak over every test made (family-wise rate [flags] F1_alpha); a missing error
    # counts as zero, which can only raise the flag; beyond a smaller partner box (no delta there) the jackknife error is used
    # A16: the family is Im Sigma at n = 0 .. F1_n_max and chi_m at m = 0 .. F1_m_max (both inclusive)
    n_max, m_max = int(need(gates, "flags", "A16", "F1_n_max")), int(need(gates, "flags", "A16", "F1_m_max"))
    irr = irreducible(lx, ly)
    mask = irr.copy()
    mask[0, 0] = False  # chi_m(0, i Omega_m != 0) = 0 by conservation
    sig = np.asarray(test.get("sigma_box", test["sigma"]))[irr][:, :n_max + 1]  # [k, n]
    assert sig.shape[1] == n_max + 1, f"the ladder file stores {sig.shape[1]} fermionic frequencies, F1 needs {n_max + 1}"
    serr = test.get("sigma_box_err_im", test.get("sigma_err_im"))
    serr = np.asarray(serr)[irr][:, :n_max + 1] if serr is not None else None
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(serr > 0, sig.imag / serr, np.where(sig.imag > 0, np.inf, -np.inf)) if serr is not None else np.where(sig.imag > 0, np.inf, -np.inf)
        if serr is not None:  # beyond a smaller partner box obsfile.combine leaves no combined error
            jk = test.get("sigma_box_err_im_jackknife")
            jk = np.asarray(jk)[irr][:, :n_max + 1] if jk is not None and "sigma_box" in test else np.full(np.shape(serr), np.nan)
            zj = np.where(jk > 0, sig.imag / jk, np.where(sig.imag > 0, np.inf, -np.inf))
            z = np.where(np.isnan(serr), np.where(np.isnan(jk), np.nan, zj), z)
    err0 = lambda key, like: np.nan_to_num(np.array(test[key], float), nan=0.0) if key in test else np.zeros(np.shape(like))
    chi = np.array(test["chi_m"], float)[..., :m_max + 1]
    assert chi.shape[-1] == m_max + 1, f"the ladder file stores {chi.shape[-1]} bosonic frequencies, F1 needs {m_max + 1}"
    chi_e = err0("chi_m_err", np.array(test["chi_m"], float))[..., :m_max + 1]
    r = np.array(test["r"], float)[:m_max, mask]  # [m-1, q], m = 1 .. m_max (reported only)
    r_e = err0("r_err", test["r"])[:m_max, mask]
    n_sig, n_chi = int((~np.isnan(z)).sum()), int(np.isfinite(chi[mask]).sum())
    # a ladder value of the family that is not finite (chi_m, Sigma at the tested momenta) is a failure that needs no
    # reference; r is reported only (A16), its non-finite values are counted apart
    nonfinite = int((~np.isfinite(chi[irr])).sum() + (~np.isfinite(np.asarray(test["sigma"])[irr][:, :n_max + 1])).sum())
    r_nonfinite = int((~np.isfinite(r)).sum())
    n_tests = n_sig + n_chi  # Im Sigma > 0 per (k, n); chi <= 0 per (q, m)
    k = replicas_of(test)
    alpha = need(gates, "flags", "F1_alpha")
    a1 = 1.0 - (1.0 - alpha) ** (1.0 / max(n_tests, 1))
    c = float(t_dist.ppf(1.0 - a1, k - 1) if k and k > 1 else norm.ppf(1.0 - a1))
    zmax = float(np.nanmax(z)) if np.isfinite(z).any() or np.isinf(z).any() else float("nan")
    chi_min = float(np.nanmin(chi[mask]))
    chi_up = float(np.nanmin((chi + c * chi_e)[mask]))
    outside = bool(np.any((r + c * r_e <= 0) | (r - c * r_e >= 1)))
    rr = np.concatenate([np.ones((1, r.shape[1])), r], axis=0)
    re = np.concatenate([np.zeros((1, r.shape[1])), r_e], axis=0)
    rise = np.diff(rr, axis=0) - c * np.sqrt(re[1:] ** 2 + re[:-1] ** 2)
    not_decreasing = bool(np.any(rise >= 0))
    out["F1_causality"] = {"critical_value": c, "non_finite_values": nonfinite, "r_non_finite_reported": r_nonfinite, "im_sigma_untested": int(np.isnan(z).sum()), "replicas": k, "n_tests": n_tests, "alpha": alpha,
                           "max_im_sigma_over_sigma": zmax, "max_im_sigma": float(np.nanmax(sig.imag)),
                           "im_sigma_positive": bool(zmax > c), "min_chi_m": chi_min, "min_chi_m_plus_c_sigma": chi_up,
                           "chi_m_nonpositive": bool(chi_up <= 0), "r_outside_0_1": outside,
                           "r_not_decreasing_in_m": not_decreasing, "largest_rise_minus_c_sigma": float(np.nanmax(rise)),
                           "r_tests": "reported, not flagged (A16)", "n_max": n_max, "m_max": m_max,
                           "raised": bool(zmax > c or chi_up <= 0 or nonfinite > 0)}
    # F2
    info = test.get("info", {})
    if test["method"] == "ladder":
        lam = info.get("lambda_magn")
        ok = lam is not None and np.isfinite(lam) and float(np.nanmin(chi[:, :, 0])) > 0
        out["F2_no_lambda"] = {"lambda_magn": lam, "min_static_chi_m": float(np.nanmin(chi[:, :, 0])), "raised": not ok}
    else:
        out["F2_no_lambda"] = {"raised": False, "note": "not a ladder file"}
    # F3
    lst = obsfile.spread_q_list(gates, lx, ly) or [p for p in fallback_points(lx, ly, False) if p != (lx // 2, ly // 2)]
    s_test = obsfile.spread_ln_e(np.array(test["e_pole"], float), lst)
    f3 = {"momenta": [list(p) for p in lst], "test_spread": s_test, "per_m": []}
    if ref["method"] == "ed":
        s_ref, s_err = obsfile.spread_ln_e(np.array(ref["e_pole"], float), lst), np.zeros(len(s_test))
    elif "e_spread" in ref and [tuple(p) for p in np.asarray(ref["spread_q"]).tolist()] == [tuple(p) for p in lst]:
        s_ref = np.array(ref["e_spread"], float)
        s_err = np.sqrt(np.array(ref["e_spread_err"], float) ** 2 + np.array(ref.get("e_spread_trotter_sys", np.zeros(len(s_ref))), float) ** 2)
    else:
        s_ref = s_err = None
    if not f3_ok[0]:
        f3.update({"raised": None, "note": "not evaluated: " + f3_ok[1]})
    elif s_ref is None or len(lst) < 2:
        f3.update({"raised": None, "note": "not evaluated: the reference file has no e_spread on this momentum list (reduce it with the gates file)"})
    else:
        for i in range(len(s_test)):
            resolved = bool(s_ref[i] > 3.0 * s_err[i])
            flat = bool(s_test[i] < s_ref[i] / 3.0)
            f3["per_m"].append({"m": i + 1, "ref_spread": float(s_ref[i]), "ref_spread_error": float(s_err[i]),
                                "test_spread": float(s_test[i]), "reference_resolved_3_sigma": resolved, "raised": bool(resolved and flat)})
        f3["raised"] = any(x["raised"] for x in f3["per_m"])
    out["F3_flat"] = f3
    return out


def dqmc_protocol(gates: dict, o: dict, mode: str = "gate") -> dict:
    """Protocol numbers of [dqmc] per dtau run; in gate mode (a production reference) also A9's walker starts: at
    least two random and two Neel starts per run."""
    d = need(gates, "dqmc")
    info = o["info"]
    runs = info["per_run"] if info.get("extrapolated") else [info]
    lt_reg = (d.get("A15") or d).get("Ltau", {}).get(f"{o['beta']:g}")  # amendment A15 replaces [dqmc] Ltau
    field_reg = (d.get("A13") or {}).get("field", {}).get(f"{o['beta']:g}")  # amendment A13
    checks = []
    for r in runs:
        dg = [x for x in (r.get("dG_last") or []) if x is not None]
        checks.append({
            "dtau": r.get("dtau"), "L_tau": r.get("L_tau"),
            "walkers": [r.get("n_walkers"), ">=", need(d, "walkers_min"), bool(r.get("n_walkers", 0) >= d["walkers_min"])],
            "bins_per_walker": [min(r.get("bins_per_walker_used") or [0]), ">=", need(d, "bins_per_walker_min"),
                                bool(min(r.get("bins_per_walker_used") or [0]) >= d["bins_per_walker_min"])],
            "thermalization_sweeps": [r.get("ntherm"), ">=", need(d, "thermalization_sweeps_min"), bool((r.get("ntherm") or 0) >= d["thermalization_sweeps_min"])],
            "dG_last_max": [max(dg) if dg else None, "<=", need(d, "dG_max_final"), bool(dg and max(dg) <= d["dG_max_final"])],
            "walkers_complete": [all(r.get("walkers_complete") or [False]), "==", True, bool(all(r.get("walkers_complete") or [False]))],
            "blocks": [r.get("n_blocks"), ">=", need(d, "binning_plateau", "min_blocks"), bool((r.get("n_blocks") or 0) >= d["binning_plateau"]["min_blocks"])],
        })
        fld = r.get("field", "HubbardSpinHirschHST")
        if field_reg is not None:
            checks[-1]["field"] = [fld, "==", field_reg, bool(fld == field_reg)]
        if fld == "HubbardDensityHirschHST":  # A13's T0 on every bin read: the density field's sign is 1
            tol, dev = need(d, "A13", "T0_sign_tol"), r.get("sign_max_abs_dev")
            checks[-1]["T0_sign"] = [dev, "<=", tol, bool(dev is not None and dev <= tol)]
        if mode == "gate":
            st = r.get("starts") or []
            ordered = "uniform" if fld == "HubbardDensityHirschHST" else "neel"  # A13: the density field has no Neel start
            checks[-1]["starts_hot_ordered"] = [[st.count("hot"), st.count(ordered)], ">=", [2, 2],
                                                bool(st.count("hot") >= 2 and st.count(ordered) >= 2)]
    ok = all(v[3] for c in checks for k, v in c.items() if isinstance(v, list))
    lts = sorted(r.get("L_tau") for r in runs)
    return {"runs": checks, "L_tau_registered": lt_reg, "L_tau_used": lts,
            "L_tau_as_registered": (sorted(lt_reg) == lts) if lt_reg else None, "extrapolated": bool(info.get("extrapolated")),
            "ok": bool(ok and (lt_reg is None or sorted(lt_reg) == lts))}


def family_of(specs: dict, dq: dict | None, mode: str) -> set:
    """Elements the comparison reads from the DQMC file: every gate element (G2 through r in gate mode, amendment
    A11), and in gate mode F3's e_spread per m (amendment A10)."""
    fam = set()
    for sp in specs.values():
        q = "r" if (sp["quantity"] == "e_pole" and mode == "gate") else sp["quantity"]
        fam |= {(q, pos_of(q, pt, idx)) for pt in sp["points"] for idx in sp["indices"]}
    if mode == "gate" and dq is not None and "e_spread" in dq:
        fam |= {("e_spread", (i,)) for i in range(len(np.atleast_1d(dq["e_spread"])))}
    return fam


def test_config(gates: dict, specs: dict, dq: dict | None, mode: str = "gate") -> dict:
    """Thresholds of the reading, the plateau test, the walker test and V1's fail branch for this comparison. The
    family of the two DQMC tests is every element the comparison reads (family_of), once per dtau run of the DQMC file;
    the plateau threshold uses the block and pair counts of the run with the fewest pairs (amendments A3, A6, A10)."""
    family = family_of(specs, dq, mode)
    info = dq["info"] if dq is not None else {}
    runs = info.get("per_run") if info.get("extrapolated") else ([info] if dq is not None else [])
    counts = [(int(r.get("n_blocks") or 0), int(r.get("n_blocks_2b") or (r.get("n_blocks") or 0) // 2)) for r in runs]
    nblk, npair = min(counts, key=lambda c: c[1]) if counts else (None, None)
    n_fam = len(family) * max(len(runs), 1)
    bp, wt = need(gates, "dqmc", "binning_plateau"), need(gates, "dqmc", "walker_test")
    out = {"noise_fraction": need(gates, "noise", "max_fraction_of_gate"), "band_sigmas": need(gates, "reading", "band_sigmas"),
           "plateau_threshold": plateau_threshold(nblk, n_fam, need(bp, "alpha"), n_pairs=npair) if npair and npair >= 4 else float("inf"),
           "walker_cut": walker_cut(n_fam, need(wt, "alpha")), "family_elements": len(family), "family_runs": max(len(runs), 1),
           "n_blocks_min": nblk, "n_pairs_min": npair}
    if mode == "v1":
        # gated elements of one comparison: G2 gates one m per q when a DQMC file chooses it
        n_v = sum(len(sp["points"]) * (1 if (sp["quantity"] == "e_pole" and dq is not None) else len(sp["indices"]))
                  for sp in specs.values() if sp["decides"])
        ed = need(gates, "ed")  # amendment A13 / A15: the V1 family read from then on
        n_fam_v = n_v * int(ed["A13"]["V1_comparisons"] if "A13" in ed else need(gates, "ed", "V1_comparisons"))
        a1 = 1.0 - (1.0 - need(gates, "ed", "V1_fail_alpha")) ** (1.0 / max(n_fam_v, 1))
        out.update({"v1_family": n_fam_v, "v1_fail_z": float(norm.ppf(1.0 - a1 / 2.0))})
    return out


def walker_verdict(results: list[dict], cfg: dict, dq: dict | None, mode: str) -> dict:
    """Walker consistency over every element read (and F3's e_spread in gate mode): fails if any p-value is below
    alpha / family size (Bonferroni). Elements of a file with walker p-values but none at that element (an error not
    finite or zero in some walker) are counted as untestable."""
    ps, untestable = [], []
    for g in results:
        for r in g["elements"]:
            for k in ("ref_walker_p", "test_walker_p"):
                v = r.get(k)
                if v is None:
                    continue
                (ps.append((v, g["name"], r["q"], r["index"])) if np.isfinite(v) else untestable.append((g["name"], r["q"], r["index"], k)))
    if mode == "gate" and dq is not None and "e_spread_walker_p" in dq:
        for i, v in enumerate(np.atleast_1d(dq["e_spread_walker_p"])):
            (ps.append((float(v), "F3_e_spread", None, i + 1)) if np.isfinite(v) else untestable.append(("F3_e_spread", None, i + 1, "ref")))
    worst = min(ps, key=lambda x: x[0]) if ps else None
    bad = [x for x in ps if x[0] < cfg["walker_cut"]]
    return {"cut": cfg["walker_cut"], "n_tested": len(ps), "n_untestable": len(untestable), "untestable": [list(x) for x in untestable],
            "smallest_p": worst[0] if worst else None, "smallest_at": worst[1:] if worst else None,
            "below_cut": [list(x) for x in bad], "ok": not bad}


LADDER_ERROR_IS = "sqrt(jackknife^2 + delta_box^2 + delta_shell^2 + delta_loop^2)"  # amendment A12


def ladder_protocol(gates: dict, o: dict) -> dict:
    """The ladder file's protocol (amendment A11): D1-D4 of [ladder.dmft_convergence] (D3 at the Sidak Student t
    bound of A10), replica count, A8's per-replica final DMFT iteration, the combined error, and the cooling start at the
    largest beta."""
    dc, lp = need(gates, "ladder", "dmft_convergence"), need(gates, "ladder", "protocol")
    info = o["info"]
    dm = info.get("dmft") or {}
    li = dm.get("ladder_input") or info.get("ladder_input") or {}
    cfg = info.get("config") or {}
    k = li.get("replicas")
    d1 = dm.get("D1_drift")
    nf, alpha = int(need(dc, "gimp_gloc_frequencies")), need(dc, "gimp_gloc_alpha")
    a1 = 1.0 - (1.0 - alpha) ** (1.0 / nf)
    crit = float(t_dist.ppf(1.0 - a1 / 2.0, k - 1)) if k and k > 1 else float("nan")
    z = np.asarray(li.get("D3_z") if li.get("D3_z") is not None else [], float)
    zmax = float(np.max(z)) if len(z) and np.isfinite(z).all() else None
    n_imp = li.get("D4_n_imp")
    fin_n, n1p = cfg.get("replica_final_nmeas"), cfg.get("n1p")
    fmin = need(gates, "ladder", "replica_final", "nmeas_fraction_of_n1p")
    src = info.get("error_sources") or {}
    # D1 with amendments A14 and A17: the slope test on the last drift_iterations iterations with the autocorrelation
    # of the stored raw output, r(k) = r1 rho^(k-1), rho = m + (1 - m) J (m: the loop's recorded mixing old share, linear
    # mixing only; J: [ladder.A14] map_contraction)
    its, nd, mix = dm.get("im_sigma0_iterations") or [], int(need(dc, "drift_iterations")), dm.get("mixing")
    d1c = None
    if len(its) >= nd and mix is not None and dm.get("mixing_strategy", "linear") == "linear":
        rho, r1 = obsfile.iteration_autocorrelation(gates, o["beta"], float(mix))
        d1c = obsfile.ar1_series(its[-nd:], rho, r1)
    checks = {
        "D1_drift_p_ar1": [d1c.get("p") if d1c else None, ">=", need(dc, "drift_pvalue_min"),
                           bool(d1c and d1c["p"] >= dc["drift_pvalue_min"])],
        "D2_rel_error": [li.get("D2_rel_error"), "<=", need(dc, "sigma0_rel_error_max"),
                         bool(li.get("D2_rel_error") is not None and li["D2_rel_error"] <= dc["sigma0_rel_error_max"])],
        "D3_max_z": [zmax, "<=", crit, bool(zmax is not None and len(z) == nf and zmax <= crit)],
        "D4_n_imp": [n_imp, "within", need(dc, "density_tol"), bool(n_imp is not None and abs(n_imp - 1.0) <= dc["density_tol"])],
        "replicas": [k, ">=", need(lp, "replicas_min"), bool(k is not None and k >= lp["replicas_min"])],
        "replica_final_nmeas": [fin_n, ">=", fmin * n1p if n1p else None, bool(fin_n and n1p and fin_n >= fmin * n1p)],
        "error_box_shell_loop": [info.get("error_is"), "==", LADDER_ERROR_IS,
                                 bool(info.get("error_is") == LADDER_ERROR_IS and src.get("box") and src.get("shell") and src.get("loop"))],
        "partners_as_registered": [info.get("partner_checks"), "all", True,
                                   bool(info.get("partner_checks") and set(info["partner_checks"]) == {"box", "shell", "loop"}
                                        and all(info["partner_checks"].values()))],
        "replica_inputs_own": [dm.get("replica_inputs"), "each from", "its own final DMFT iteration",
                               bool(dm.get("replica_inputs") and len(dm["replica_inputs"]) == k
                                    and len(set(dm["replica_inputs"])) == k and all(x.startswith("../final") for x in dm["replica_inputs"]))],
    }
    betas = need(gates, "model", "beta_t")
    if abs(o["beta"] - max(betas)) < 1e-9 and len(betas) > 1:
        st, sb = dm.get("start") or "", dm.get("start_beta")
        checks["cooling_start"] = [[st, sb], "readold from beta", min(betas),
                                   bool(st.startswith("readold") and sb is not None and abs(sb - min(betas)) < 1e-9)]
    return {"checks": checks, "D3_critical_value": crit, "D1_ar1": d1c, "D1_ols_not_read": d1, "ok": all(v[3] for v in checks.values())}


def compare(ref_path: Path, test_path: Path, gates: dict, mode: str = "gate") -> dict:
    ref, test = obsfile.read_obs(ref_path), obsfile.read_obs(test_path)
    for k in ("Lx", "Ly"):
        assert ref[k] == test[k], f"files differ in {k}"
    for k in ("U", "beta", "mu"):
        assert abs(ref[k] - test[k]) < 1e-9 * max(1.0, abs(ref[k])), f"files differ in {k}: {ref[k]} vs {test[k]}"
    lx, ly = ref["Lx"], ref["Ly"]
    dq = ref if ref["method"] == "dqmc" else (test if test["method"] == "dqmc" else None)
    specs = {n: sp for n, sp in build_specs(gates, lx, ly, mode).items()
             if not (sp["quantity"] == "R" and not ("g_half" in ref and "g_half" in test))}
    cfg = test_config(gates, specs, dq, mode)
    results = []
    for name, spec in specs.items():
        rows = gate_elements(spec, ref, test, cfg, mode)
        if name == "G2_single_pole_E":
            select_gate_m(rows, dq, "ref")
        if name == "S2_gap_ratio":
            verdict_s2(rows)
        results.append(summarize(name, spec, rows, mode))
    walkers = walker_verdict(results, cfg, dq, mode)
    if not walkers["ok"]:  # the DQMC file's walkers disagree: no element of it is a reference
        for g in results:
            for r in g["elements"]:
                r["outcome"] = "protocol_failed"
                r["walker_test_failed"] = True
        results = [summarize(g["name"], specs[g["name"]], g["elements"], mode) for g in results]
    lat = gates.get("lattices", {})
    label = "primary" if lx == ly == lat.get("primary") else ("secondary" if lx == ly and lx in lat.get("secondary", []) else "unregistered lattice")
    out = {"mode": mode, "reference": {"path": str(ref_path), "method": ref["method"]}, "test": {"path": str(test_path), "method": test["method"]},
           "lattice": [lx, ly], "lattice_role": label, "U": ref["U"], "beta": ref["beta"], **cfg, "gates": results}
    out["walker_test"] = walkers
    deciding = [g for g in results if g["decides"]]
    oc = [g["outcome"] for g in deciding]
    dq_ok = True
    if dq is not None:
        out["dqmc_protocol"] = dqmc_protocol(gates, dq, mode)
        dq_ok = out["dqmc_protocol"]["ok"] and walkers["ok"]
    # Outcome precedence (amendment A11): an unreliable reference or ladder input never yields a miss or a fail
    if mode == "v1":
        out["outcome"] = "protocol_failed" if not dq_ok else ("fail" if "fail" in oc else ("protocol_failed" if "protocol_failed" in oc else "pass"))
        return out
    lad_ok = True
    if test["method"] == "ladder":
        out["ladder_protocol"] = ladder_protocol(gates, test)
        lad_ok = out["ladder_protocol"]["ok"]
    f3_ok = (True, "")
    if dq is not None:
        bad = []
        if not dq_ok:
            bad.append("the DQMC protocol or walker test failed")
        pl = np.atleast_1d(dq.get("e_spread_plateau", np.array([])))
        if np.any(np.asarray(pl, float) > cfg["plateau_threshold"]):
            bad.append("e_spread fails the binning-plateau test")
        f3_ok = (not bad, "; ".join(bad))
    out["flags"] = flags(gates, ref, test, f3_ok)
    raised = [k for k, v in out["flags"].items() if v.get("raised")]
    out["flags_raised"] = raised
    ladder_flags = [k for k in raised if k in ("F1_causality", "F2_no_lambda")]
    if not lad_ok:
        out["outcome"] = "protocol_failed"
    elif ladder_flags:
        out["outcome"] = "miss"
    elif not dq_ok:
        out["outcome"] = "protocol_failed"
    else:
        out["outcome"] = "miss" if ("miss" in oc or raised) else ("protocol_failed" if "protocol_failed" in oc else "pass")
    return out


def report(res: dict) -> None:
    print(f"{res['mode']}: {res['test']['method']} against {res['reference']['method']}, {res['lattice'][0]} x {res['lattice'][1]} "
          f"({res['lattice_role']}), U = {res['U']}, beta = {res['beta']}")
    for g in res["gates"]:
        w = g["worst"]
        where = (f"worst at q {w['q']} index {w['index']}: test {w['test']:.6g} +- {w['test_error']:.2g}, ref {w['ref']:.6g} +- {w['ref_error']:.2g}, "
                 f"diff {w['diff']:+.3g}, limit {w['limit']:.3g}") if w else "no finite element"
        tag = "" if g["decides"] else " (supplementary)"
        print(f"  {g['outcome']:16s} {g['name']}{tag}, momenta {g['momenta']}, {g['n_gated']} gated, {g['counts']}: {where}")
        if res["mode"] == "v1":
            pulls = [abs(r["pull"]) for r in g["elements"] if r.get("pull") is not None and np.isfinite(r["pull"])]
            n3 = sum(not r["within_3_sigma"] for r in g["elements"] if r["gated"])
            ng = sum(not r["within_gate_third"] for r in g["elements"] if r["gated"])
            print(f"                   largest |DQMC - ED| / sigma over all {len(pulls)} elements {max(pulls) if pulls else float('nan'):.2f}; "
                  f"gated elements beyond 3 sigma: {n3}, beyond a third of the gate: {ng}")
        if g["name"] == "S2_gap_ratio":
            print("                   verdicts (ref / test): " + ", ".join(f"{r['q']}: {r.get('ref_verdict')} / {r.get('test_verdict')}" for r in g["elements"]))
    for k, v in res.get("flags", {}).items():
        print(f"  flag {k}: {'RAISED' if v.get('raised') else ('not evaluated' if v.get('raised') is None else 'not raised')} "
              + json.dumps({a: b for a, b in v.items() if a not in ('per_m', 'momenta', 'raised')}, default=obsfile._json))
    if "dqmc_protocol" in res:
        p = res["dqmc_protocol"]
        print(f"  DQMC protocol: {'ok' if p['ok'] else 'NOT as registered'}; L_tau used {p['L_tau_used']}, registered {p['L_tau_registered']}")
        for c in p["runs"]:
            bad = {k: v[:3] for k, v in c.items() if isinstance(v, list) and not v[3]}
            if bad:
                print(f"    dtau {c['dtau']}: {bad}")
    if "ladder_protocol" in res:
        lp = res["ladder_protocol"]
        bad = {k: v[:3] for k, v in lp["checks"].items() if not v[3]}
        print(f"  ladder protocol: {'ok' if lp['ok'] else 'NOT as registered'}" + (f"; failing {bad}" if bad else ""))
    w = res.get("walker_test", {})
    print(f"  walker test: {'ok' if w.get('ok') else 'FAILED'}; smallest p {w.get('smallest_p')} at {w.get('smallest_at')}, "
          f"cut {w.get('cut'):.2e} over {w.get('n_tested')} tested ({w.get('n_untestable')} untestable); plateau threshold "
          f"{res['plateau_threshold']:.4f} ({res['family_elements']} elements x {res['family_runs']} runs, {res['n_blocks_min']} blocks, "
          f"{res['n_pairs_min']} pairs)" + (f"; V1 fail z {res['v1_fail_z']:.3f} over {res['v1_family']}" if "v1_fail_z" in res else ""))
    print(f"OUTCOME: {res['outcome']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--mode", choices=("gate", "v1"), default="gate")
    ap.add_argument("--gates", type=Path, default=None, help="default: ../gates.toml")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    try:
        gates = obsfile.load_gates(a.gates)
        if gates is None:
            raise ConfigError("no gates file")
        res = compare(a.reference, a.test, gates, a.mode)
    except ConfigError as exc:
        print(f"config error: {exc}")
        sys.exit(64)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=obsfile._json))
    report(res)
    sys.exit({"pass": 0, "miss": 1, "fail": 1, "protocol_failed": 2}[res["outcome"]])
