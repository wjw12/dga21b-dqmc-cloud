#!/usr/bin/env python3
"""The DQMC hopping matrix (kinetic.txt of every walker of a run) against the lattice-sum folding used by thermal ED
and by the ladder's k-grid: K[r, r'] = (1/N) sum_k eps_k e^{i k (r - r')}, sites numbered x + Lx y.

  check_hopping.py RUN_DIR [--tol 1e-12]

Two tests: the matrix itself in that site order, and (independent of the order) its spectrum against eps_k.
"""
import argparse
import glob
import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import obsfile
import thermal_ed

ap = argparse.ArgumentParser()
ap.add_argument("run_dir", type=Path)
ap.add_argument("--tol", type=float, default=None, help="default: [ed] V1_hopping_matrix of the gates file")
a = ap.parse_args()
tol = a.tol if a.tol is not None else obsfile.load_gates()["ed"]["V1_hopping_matrix"]
ok = True
for w in sorted(glob.glob(str(a.run_dir / "w-*"))):
    p = tomllib.loads((Path(w) / "params.toml").read_text())
    lx, ly = p["Lx"], p["Ly"]
    k = np.loadtxt(Path(w) / "kinetic.txt").reshape(lx * ly, lx * ly)
    ek = obsfile.eps_k(lx, ly)
    x, y = np.arange(lx * ly) % lx, np.arange(lx * ly) // lx
    kx, ky = 2 * np.pi * np.arange(lx) / lx, 2 * np.pi * np.arange(ly) / ly
    ph = np.exp(1j * (kx[:, None, None] * x[None, None, :] + ky[None, :, None] * y[None, None, :])).reshape(lx * ly, -1)
    ref = (ph.T * ek.ravel()[None, :]) @ ph.conj() / (lx * ly)
    dev_m = float(np.abs(k - ref).max())
    dev_s = float(np.abs(np.sort(np.linalg.eigvalsh(k)) - np.sort(ek.ravel())).max())
    # the matrix thermal ED diagonalizes (its own construction, site order of thermal_ed.torus)
    dev_e = float(np.abs(np.sort(np.linalg.eigvalsh(thermal_ed.torus(lx, ly)[1])) - np.sort(ek.ravel())).max()) if lx * ly <= 8 else None
    good = dev_m <= tol and dev_s <= tol and (dev_e is None or dev_e <= tol)
    ok &= good
    print(f"{w}: {lx} x {ly}  max |K - lattice sum| = {dev_m:.2e}, spectrum against eps_k: DQMC {dev_s:.2e}, ED {dev_e if dev_e is None else format(dev_e, '.2e')}  "
          f"(tolerance {tol:g})  {'PASS' if good else 'FAIL'}")
sys.exit(0 if ok else 1)
