#!/usr/bin/env python3
"""Reading of the DMFT seed study (README, A4 and A8): D1, D2, D4 per seed run, D3 recorded only, and the branch rule
with sigma = sqrt(SE_rep^2 + s_iter^2) per seed (s_iter: standard deviation over the loop's last six iterations).
Amendments A14, A17: D1 and s_iter are autocorrelation-corrected (obsfile.ar1_series with the raw output's
autocorrelation r1 rho^(k-1), rho = m + (1 - m) J, from the run's mixing old share m and the registered contraction J at
its beta): D1 is the calibrated slope test, s_iter the stationary standard deviation of one iteration. The uncorrected numbers are kept as *_uncorrected, not read.

  dmft_study.py RUN_DIR [--gates ../../gates.toml]                  one loop (the A14 polish), read on its own

  dmft_study.py RUN_DIR_A RUN_DIR_B [--gates ../../gates.toml]     two seed runs at one beta (summary.json each)

A loop-only run (stop_after "dmft": no replicas) is read from its last iteration, with sigma = s_iter (SE_rep = 0); D1 as
registered, D4 on the last iteration's filling, D2 not available. Such a run serves as a branch partner or an A12 loop partner.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import obsfile  # noqa: E402


def read(run: Path, dc: dict, gates: dict) -> dict:
    s = json.loads((run / "summary.json").read_text())
    dm, li = s["dmft"], s.get("ladder_input") or s["dmft"].get("ladder_input")
    im = np.array(dm["im_sigma0_iterations"], float)
    n6 = int(dc["drift_iterations"])
    mix = dm.get("mixing")
    mix = s["config"].get("dmft_mixing") if mix is None else mix
    assert dm.get("mixing_strategy", "linear") == "linear", dm.get("mixing_strategy")
    rho, r1 = obsfile.iteration_autocorrelation(gates, float(s["config"]["beta"]), float(mix))  # raw output (A17)
    a1 = obsfile.ar1_series(im[-n6:], rho, r1)
    ad = obsfile.ar1_series(np.array(dm["docc_last6"], float), rho, r1)
    d1 = {"p": a1["p"], "ar1": a1, "uncorrected": dm["D1_drift"]}
    if li is None:  # loop only
        out = {"run": str(run), "start": dm.get("start", s["config"].get("dmft_seed")), "start_beta": dm.get("start_beta"),
               "loop_only": True, "iterations": len(im), "D1_p": d1["p"] if d1 else None,
               "D1_pass": bool(d1 and d1["p"] >= dc["drift_pvalue_min"]), "D2": None, "D2_pass": None,
               "D4_n_imp": dm["n_imp_last6"][-1], "D4_pass": bool(abs(dm["n_imp_last6"][-1] - 1.0) <= dc["density_tol"]),
               "replicas": 0,
               "im_sigma0": float(im[-1]), "im_sigma0_se_rep": 0.0, "im_sigma0_s_iter": a1["sigma_x"],
               "im_sigma0_s_iter_uncorrected": float(np.std(im[-n6:], ddof=1)), "rho": rho, "r1": r1, "tau_int": a1["tau_int"],
               "im_sigma0_last6_mean": a1["mean"], "im_sigma0_last6_mean_sigma": a1["sigma_mean"],
               "d": float(dm["docc_last6"][-1]), "d_se_rep": 0.0, "d_s_iter": ad["sigma_x"],
               "core_seconds": s.get("core_seconds")}
        out["sigma_im_sigma0"], out["sigma_d"] = out["im_sigma0_s_iter"], out["d_s_iter"]
        out["passes_D1_D2_D4"] = out["D1_pass"] and out["D4_pass"]  # the criteria a loop-only run can be read on
        return out
    k = li["replicas"]
    d_mean, d_se = s["d_imp_1p_stage"] if "d_imp_1p_stage" in s else (dm["d_imp_1p_stage"], None)
    out = {"run": str(run), "start": dm.get("start", s["config"].get("dmft_seed")), "iterations": len(im),
           "D1_p": d1["p"] if d1 else None, "D1_pass": bool(d1 and d1["p"] >= dc["drift_pvalue_min"]),
           "D2": li["D2_rel_error"], "D2_pass": bool(li["D2_rel_error"] <= dc["sigma0_rel_error_max"]),
           "D3_z_max_not_read": li.get("D3_z_max"), "D4_n_imp": li["D4_n_imp"],
           "D4_pass": bool(abs(li["D4_n_imp"] - 1.0) <= dc["density_tol"]), "replicas": k,
           "im_sigma0": li["im_sigma0"], "im_sigma0_se_rep": li["im_sigma0_sem"],
           "im_sigma0_s_iter": a1["sigma_x"], "im_sigma0_s_iter_uncorrected": float(np.std(im[-n6:], ddof=1)),
           "rho": rho, "r1": r1, "tau_int": a1["tau_int"],
           "d": d_mean, "d_se_rep": d_se, "d_s_iter": ad["sigma_x"],
           "core_seconds": s.get("core_seconds")}
    out["sigma_im_sigma0"] = float(np.hypot(out["im_sigma0_se_rep"], out["im_sigma0_s_iter"]))
    out["sigma_d"] = float(np.hypot(out["d_se_rep"] or 0.0, out["d_s_iter"]))
    out["passes_D1_D2_D4"] = out["D1_pass"] and out["D2_pass"] and out["D4_pass"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--gates", type=Path, default=None)
    a = ap.parse_args()
    gates = obsfile.load_gates(a.gates)
    dc = gates["ladder"]["dmft_convergence"]
    r = [read(x, dc, gates) for x in a.runs]
    for x in r:
        print(json.dumps(x, default=float))
    if len(r) == 1:
        return
    assert len(r) == 2, "one loop, or two seed runs at one beta"
    both = r[0]["passes_D1_D2_D4"] and r[1]["passes_D1_D2_D4"]
    z_s = abs(r[0]["im_sigma0"] - r[1]["im_sigma0"]) / np.hypot(r[0]["sigma_im_sigma0"], r[1]["sigma_im_sigma0"])
    z_d = abs(r[0]["d"] - r[1]["d"]) / np.hypot(r[0]["sigma_d"], r[1]["sigma_d"])
    two = bool(both and (z_s > 3.0 or z_d > 3.0))
    print(json.dumps({"both_pass_D1_D2_D4": both, "z_im_sigma0": float(z_s), "z_d": float(z_d), "two_solutions": two}))


if __name__ == "__main__":
    main()
