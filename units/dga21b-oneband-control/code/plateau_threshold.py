#!/usr/bin/env python3
"""Thresholds of the two registered DQMC error-consistency tests, and their false-alarm rates measured on synthetic
uncorrelated data through dqmc_post.py's own rebin and jackknife.

Binning plateau (README, amendment A3). Per element, g = sqrt(2 N2 / N) err(2b) / err(b) - 1, the growth of the
jackknife error when pairs of consecutive blocks of a walker are merged (N blocks, N2 pairs; the factor removes the
bias from a walker's unpaired last block, which the merged sample leaves out). Uncorrelated blocks give g near 0;
blocks still correlated give g > 0, so the test is one-sided. For N uncorrelated Gaussian blocks the jackknife error of
a mean is the standard error, and (1 + g)^2 = (N - 1) / (N2 - 1) * X / (X + Y + Z) with X ~ chi2(N2 - 1) (pair means),
Y ~ chi2(N2) (within pairs) and Z ~ chi2(N - 2 N2) (unpaired blocks) independent, so X / (X + Y + Z) ~
Beta((N2 - 1)/2, (N - N2)/2) (amendment A10). threshold(N, n, n_pairs=N2) is the value c with
P(max over n independent elements of g > c) = alpha (Sidak); correlated elements make the family-wise rate smaller.

Walker consistency (amendment A6). Per element, a one-way analysis of variance of the W walker estimates x_w: with n_w
blocks and jackknife error e_w per walker, the pooled per-block variance s^2 = sum_w (n_w - 1) n_w e_w^2 / sum_w (n_w - 1),
xbar = sum_w n_w x_w / sum_w n_w, and F = sum_w n_w (x_w - xbar)^2 / ((W - 1) s^2) against F(W - 1, sum_w (n_w - 1)).
Pooling the variance removes the error-on-error of single walkers (a chi^2 with each walker's own error fires too
often with ~200 blocks per walker). A file fails if any of n elements has p < alpha / n (Bonferroni).

  plateau_threshold.py [--reps R]      measure both false-alarm rates on synthetic data and print them
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import f as f_dist

ALPHA = 0.05


def threshold(n_blocks: int, n_elements: int, alpha: float = ALPHA, n_pairs: int | None = None) -> float:
    """Plateau threshold c: one-sided family-wise false-alarm rate alpha over n_elements uncorrelated elements, for
    n_blocks blocks of which n_pairs pairs enter the merged sample (default n_blocks // 2)."""
    n = int(n_blocks)
    n2 = n // 2 if n_pairs is None else int(n_pairs)
    a1 = 1.0 - (1.0 - alpha) ** (1.0 / max(int(n_elements), 1))
    q = beta_dist.ppf(1.0 - a1, (n2 - 1) / 2, (n - n2) / 2)
    return float(np.sqrt((n - 1) / (n2 - 1) * q) - 1.0)


def walker_p(vals: np.ndarray, errs: np.ndarray, counts) -> np.ndarray:
    """vals, errs [walker, ...], counts [walker] (blocks per walker) -> p-value per element of the pooled-variance
    F test (nan where an error is not positive or not finite)."""
    n = np.asarray(counts, float).reshape((-1,) + (1,) * (vals.ndim - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = np.isfinite(vals).all(0) & np.isfinite(errs).all(0) & (errs > 0).all(0)
        dof_w = float((n - 1).sum())
        s2 = ((n - 1) * n * errs**2).sum(0) / dof_w
        mean = (n * vals).sum(0) / n.sum()
        f = (n * (vals - mean) ** 2).sum(0) / ((vals.shape[0] - 1) * s2)
    return np.where(ok, f_dist.sf(f, vals.shape[0] - 1, dof_w), np.nan)


def walker_cut(n_elements: int, alpha: float = ALPHA) -> float:
    return alpha / max(int(n_elements), 1)


def _synthetic(reps: int, n_walkers: int, per_walker: int, n_elem: int, kind: str, rng) -> tuple[float, float, float]:
    """Fraction of synthetic files on which each test fires, through dqmc_post.rebin and dqmc_post.jackknife."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dqmc_post import jackknife, rebin

    fn = lambda m: {"x": m["x"]}
    c = threshold(n_walkers * per_walker, n_elem, n_pairs=n_walkers * (per_walker // 2))  # as compare.py
    cut = walker_cut(n_elem)
    walker = np.repeat(np.arange(n_walkers), per_walker)
    fired_p = fired_w = 0
    gmax = []
    for _ in range(reps):
        if kind == "gauss":
            x = rng.standard_normal((n_walkers * per_walker, n_elem))
        else:  # heavy tails: Student t with 6 degrees of freedom (excess kurtosis 3)
            x = rng.standard_t(6, (n_walkers * per_walker, n_elem))
        e1 = jackknife({"x": x}, fn)[1]["x"]
        x2, _ = rebin(x, walker, 2)
        e2 = jackknife({"x": x2}, fn)[1]["x"]
        g = np.sqrt(2.0 * len(x2) / len(x)) * e2 / e1 - 1.0
        gmax.append(g.max())
        fired_p += g.max() > c
        vals, errs = [], []
        for w in range(n_walkers):
            v, e = jackknife({"x": x[walker == w]}, fn)
            vals.append(v["x"])
            errs.append(e["x"])
        fired_w += np.nanmin(walker_p(np.array(vals), np.array(errs), [per_walker] * n_walkers)) < cut
    return fired_p / reps, fired_w / reps, c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    print(f"alpha = {ALPHA}; {a.reps} synthetic files per row; binomial error of a rate near 0.05: "
          f"{np.sqrt(0.05 * 0.95 / a.reps):.3f}")
    print("walkers  blocks/walker  blocks  elements  data   plateau c  plateau rate  walker rate")
    # 40 elements: the gated and reported elements of one 8 x 8 run; 120: three dtau runs of 8 x 8 (one family)
    for nw, pw, ne in ((6, 67, 40), (6, 196, 40), (6, 196, 120), (6, 400, 120)):
        for kind in ("gauss", "t6"):
            fp, fw, c = _synthetic(a.reps, nw, pw, ne, kind, rng)
            print(f"{nw:7d}  {pw:13d}  {nw * pw:6d}  {ne:8d}  {kind:5s}  {c:9.4f}  {fp:12.3f}  {fw:11.3f}")
