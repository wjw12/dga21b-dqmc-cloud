#!/usr/bin/env python3
"""Write a machine-specific cloud manifest for the DGA2-1B stage-1 DQMC production run."""
import json
import math
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
CODE = REPO / "units/dga21b-oneband-control/code"
OUT = REPO / "cloud-manifest.json"


def parse_cpu_list(text):
    out = []
    for part in text.split(","):
        a, sep, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1) if sep else [int(a)])
    return sorted(set(out))


def compress_cpus(cpus):
    ranges = []
    for c in cpus:
        if not ranges or c != ranges[-1][1] + 1:
            ranges.append([c, c])
        else:
            ranges[-1][1] = c
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)


def physical_slots(cpus):
    slots, seen = [], set()
    for c in cpus:
        if c in seen:
            continue
        try:
            text = Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()
            sib = [s for s in parse_cpu_list(text) if s in cpus]
        except OSError:
            sib = [c]
        seen.update(sib)
        slots.append(sib)
    return slots


def dqmc_job(name, ltau, nbins, seed):
    walkers = 6
    return {
        "type": "dqmc",
        "name": name,
        "L": 8,
        "U": 9.9,
        "beta": 9.64,
        "ltau": ltau,
        "walkers": walkers,
        "ntherm": 2000,
        "nbins": nbins,
        "binsize": 50,
        "seed": seed,
        "mem_GB": 1.3,
        "reduce": {"skip_bins": 0, "rebin": 1},
        "starts": ["hot" if i % 2 == 0 else "neel" for i in range(walkers)],
    }


def main():
    import os
    try:
        cpus = sorted(set(os.sched_getaffinity(0)))
    except Exception:
        cpus = list(range(os.cpu_count() or 8))

    slots = physical_slots(cpus)
    max_tasks = min(18, len(slots))
    try:
        mem_kb = int(next(x.split()[1] for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemTotal:")))
        mem_budget = max(8, math.floor(0.80 * mem_kb / 1024**2))
    except Exception:
        mem_budget = 48
    memory_total = min(28, mem_budget)

    jobs = [
        dqmc_job("L8_b9p64_lt384", 384, 1200, 838400),
        dqmc_job("L8_b9p64_lt256", 256, 600, 825600),
        dqmc_job("L8_b9p64_lt192", 192, 600, 8192),
        {"type": "extrapolate", "name": "L8_b9p64", "from": ["L8_b9p64_lt192", "L8_b9p64_lt256", "L8_b9p64_lt384"]},
    ]
    man = {
        "julia": shutil.which("julia") or "julia",
        "python": sys.executable,
        "name": "dga21b-dqmc-stage1-cloud",
        "root": str(REPO / "runs/dqmc-stage1"),
        "cpus": compress_cpus(cpus),
        "max_tasks": max_tasks,
        "memory_total_GB": memory_total,
        "core_hour_ceiling": 100,
        "env": {
            "JULIA_PROJECT": str(CODE),
            "JULIA_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        },
        "_note": (
            "Stage 1 of the registered beta*t=9.64 production plan, 8x8 only. The registered six-walker "
            "stage-1 allocation is unchanged: 1200/600/600 bins of 50 measurements per walker at "
            "L_tau 384/256/192. The cloud gain is concurrency: all three time steps run together instead of "
            "serially behind one six-core group. Do not reduce measurements or change bin size. "
            "The 100 core-hour ceiling is a cloud spending guard inside the registered 320 core-hour DQMC share."
        ),
        "jobs": jobs,
    }
    OUT.write_text(json.dumps(man, indent=1) + "\n")
    print(f"wrote {OUT}")
    print(f"CPUs {man['cpus']}; physical slots {len(slots)}; max tasks {max_tasks}; memory scheduler limit {memory_total} GiB")


if __name__ == "__main__":
    main()
