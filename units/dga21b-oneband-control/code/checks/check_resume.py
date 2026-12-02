#!/usr/bin/env python3
"""Resuming dqmc_run.jl: a walker killed in mid-run and started again must write the same bins as an uninterrupted
walker with the same seed.

  check_resume.py JULIA OUT_DIR [--L 4] [--ltau 96] [--nbins 30] [--binsize 20] [--kill-at-bin 8]

Runs the walker twice in OUT_DIR/{straight,resumed}: once to the end, once killed (SIGKILL, so nothing is flushed)
after bin `kill-at-bin` has been written and then started again with the same command. Every dataset of every bin
file is compared exactly.
"""
import argparse
import glob
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import h5py
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("julia")
ap.add_argument("out", type=Path)
ap.add_argument("--L", type=int, default=4)
ap.add_argument("--ltau", type=int, default=96)
ap.add_argument("--nbins", type=int, default=30)
ap.add_argument("--binsize", type=int, default=20)
ap.add_argument("--kill-at-bin", type=int, default=8)
a = ap.parse_args()
drv = str(Path(__file__).resolve().parents[1] / "dqmc_run.jl")


def cmd(d):
    return [a.julia, drv, "--out", str(d), "--walker", "1", "--seed", "77", "--L", str(a.L), "--U", "9.9", "--beta", "9.64",
            "--ltau", str(a.ltau), "--ntherm", "100", "--nbins", str(a.nbins), "--binsize", str(a.binsize), "--checkpoint-min", "0.02"]


def bins_done(d):
    st = d / "w-1" / "status.toml"
    return tomllib.loads(st.read_text()).get("bins_done", 0) if st.exists() else 0


straight, resumed = a.out / "straight", a.out / "resumed"
subprocess.run(cmd(straight), check=True, stdout=subprocess.DEVNULL)
p = subprocess.Popen(cmd(resumed), stdout=subprocess.DEVNULL)
while p.poll() is None and bins_done(resumed) < a.kill_at_bin:
    time.sleep(0.2)
assert p.poll() is None, "the walker finished before it could be killed: raise --nbins"
p.send_signal(signal.SIGKILL)
p.wait()
at = bins_done(resumed)
out = subprocess.run(cmd(resumed), check=True, capture_output=True, text=True).stdout
worst, n = 0.0, 0
for f in sorted(glob.glob(str(straight / "w-1" / "bins" / "pID-0" / "bin-*.h5"))):
    g = resumed / "w-1" / "bins" / "pID-0" / Path(f).name
    with h5py.File(f, "r") as x, h5py.File(g, "r") as y:
        def visit(name, obj):
            global worst, n
            if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "fc":
                worst = max(worst, float(np.abs(obj[()] - y[name][()]).max()))
                n += 1
        x.visititems(visit)
ok = worst == 0.0 and bins_done(resumed) == a.nbins
print(f"killed after bin {at} of {a.nbins}; resume said: {out.strip().splitlines()[0] if out.strip() else ''}")
print(f"{'PASS' if ok else 'FAIL'}: {n} datasets in {a.nbins} bins compared, largest difference {worst:.1e}")
sys.exit(0 if ok else 1)
