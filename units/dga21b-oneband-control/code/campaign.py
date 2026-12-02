#!/usr/bin/env python3
"""Driver of a manifest of DGA2-1B step-1 jobs: pins tasks to CPUs, counts core-hours of running and finished tasks
against a ceiling, stops everything at the ceiling, and resumes from the outputs.

  campaign.py MANIFEST.json            run (or resume) the manifest; meant to run inside a capped systemd unit,
                                       see launch_campaign.sh
  campaign.py MANIFEST.json --status   print the ledger and the state of every task, start nothing
  campaign.py MANIFEST.json --dry-run  print the commands, start nothing

MANIFEST.json:
  {"name": "dga21b-step1",                       systemd unit name used by launch_campaign.sh
   "root": "~/.cache/dga21b/runs",               outputs: root/<job name>/..., root/ledger.json, root/logs/
   "cpus": "0-11",                               CPUs this campaign may use (taskset list syntax)
   "max_tasks": 6,                               tasks at once; default: number of physical cores inside `cpus`
   "memory_total_GB": 8,                         cap of the systemd unit (launch_campaign.sh); tasks carrying
                                                 "mem_GB" are also held back while their sum would exceed it
   "core_hour_ceiling": 500,                     running tasks count; at the ceiling all tasks are stopped
   "julia": ".../.compute/envs/julia/bin/julia", "python": ".../.compute/envs/b/bin/python",
   "dga_python": "~/.cache/dga1-venv/bin/python", "env": {"DGA_C_ENV": "...", ...},
   "jobs": [
     {"type": "dqmc", "name": "L4_b9p64_lt192", "L": 4, "U": 9.9, "beta": 9.64, "ltau": 192, "walkers": 6,
      "ntherm": 2000, "nbins": 40, "binsize": 50, "seed": 1, "mem_GB": 1.3, "extra": {"nreflect": 1},
      "reduce": {"skip_bins": 2}},                 ("Ly" for a rectangle; "dtau" in place of "ltau")
     {"type": "extrapolate", "name": "L4_b9p64", "from": ["L4_b9p64_lt096", "L4_b9p64_lt128", "L4_b9p64_lt192"]},
     {"type": "ladder", "name": "lad_L4_b9p64", "cores": 6, "config": {... ladder_run.py config, without work_root ...}},
     {"type": "ed", "name": "ed_2x2_b9p64", "cores": 2, "lx": 2, "ly": 2, "U": 9.9, "beta": 9.64}]}

A dqmc job is `walkers` one-core tasks (walker w has seed `seed` + 1000 w), followed by `dqmc_post.py reduce` into
root/<name>/obs.h5 once all its walkers are complete. An extrapolate job runs `dqmc_post.py extrapolate` on the obs.h5
of the dqmc jobs it names, into root/<name>/obs.h5. The ladder writes root/<name>/obs_ladder.h5, ED root/<name>/obs_ed.h5.
A ladder job may name ladder jobs it must follow in "after" (a warm start from another run's dmft.hdf5). A task occupies whole physical cores: each slot is one core with
its hyperthread siblings (from /sys), so six walkers fill six cores. Tasks start in manifest order when enough slots
are free. Core-hours = sum over tasks of wall time x cores (the cores a task was given, whether or not it used them),
kept in root/ledger.json across invocations. Every task is resumable on its own (DQMC checkpoints, ladder stages,
cached eigen-decomposition), and a task whose output is complete is skipped, so restarting the unit continues the
manifest. SIGTERM (systemctl --user stop) stops the tasks and saves the ledger.
Exit code: 0 all tasks complete, 3 a task failed, 4 stopped at the core-hour ceiling, 5 terminated by a signal.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def expand(p: str) -> str:
    return os.path.expanduser(os.path.expandvars(p))


def parse_cpus(spec: str) -> list[int]:
    out = []
    for part in str(spec).split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return sorted(set(out))


def core_slots(cpus: list[int]) -> list[list[int]]:
    """Physical cores inside `cpus`: each slot lists the allowed hyperthreads of one core."""
    slots, seen = [], set()
    for c in cpus:
        if c in seen:
            continue
        try:
            sib = parse_cpus(Path(f"/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list").read_text().strip())
        except OSError:
            sib = [c]
        sib = [s for s in sib if s in cpus]
        seen.update(sib)
        slots.append(sib)
    return slots


class Task:
    def __init__(self, name, cmd, cores, done, log, env=None, mem=0.0, after=None, cwd=None):
        self.name, self.cmd, self.cores, self.done, self.log = name, cmd, cores, done, log
        self.env, self.mem, self.after, self.cwd = env or {}, mem, after or [], cwd
        self.proc, self.t_start, self.slots, self.state = None, None, [], "pending"


def dqmc_walker_done(wdir: Path, nbins: int) -> bool:
    st = wdir / "status.toml"
    if not st.exists():
        return False
    s = tomllib.loads(st.read_text())
    return bool(s.get("complete")) and s.get("bins_done", 0) >= nbins


def build_tasks(man: dict) -> list[Task]:
    root = Path(expand(man["root"]))
    logs = root / "logs"
    tasks = []
    for job in man["jobs"]:
        name, jdir = job["name"], root / job["name"]
        if job["type"] == "dqmc":
            walkers = []
            for w in range(1, job["walkers"] + 1):
                args = {"out": jdir, "walker": w, "L": job["L"], "U": job["U"], "beta": job["beta"],
                        "seed": job.get("seed", 1) + 1000 * w, "ntherm": job["ntherm"], "nbins": job["nbins"],
                        "binsize": job["binsize"], **job.get("extra", {})}
                for k in ("Ly", "ltau", "dtau"):
                    if k in job:
                        args[k] = job[k]
                if "starts" in job:  # per-walker field start, hot or neel (amendment A9)
                    args["start"] = job["starts"][w - 1]
                assert "ltau" in job or "dtau" in job, f"{name}: give ltau or dtau"
                cmd = [expand(man["julia"]), str(HERE / "dqmc_run.jl")] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
                t = Task(f"{name}/w{w}", cmd, 1, lambda d=jdir / f"w-{w}", n=job["nbins"]: dqmc_walker_done(d, n),
                         logs / f"{name}.w{w}.log", mem=job.get("mem_GB", 0.0))
                walkers.append(t.name)
                tasks.append(t)
            red = job.get("reduce", {})
            cmd = [expand(man["python"]), str(HERE / "dqmc_post.py"), "reduce", str(jdir), "--out", str(jdir / "obs.h5"),
                   "--skip-bins", str(red.get("skip_bins", 0)), "--rebin", str(red.get("rebin", 1))]
            marker = jdir / "obs.done.json"

            def reduced(marker=marker, job=job, red=red):  # redone when the run was extended or the reduction changed
                return marker.exists() and json.loads(marker.read_text()) == {"nbins": job["nbins"], "walkers": job["walkers"], **red}

            tasks.append(Task(f"{name}/reduce", cmd, 1, reduced, logs / f"{name}.reduce.log", after=walkers,
                              env={"CAMPAIGN_MARKER": str(marker), "CAMPAIGN_MARKER_JSON": json.dumps({"nbins": job["nbins"], "walkers": job["walkers"], **red})}))
        elif job["type"] == "extrapolate":
            srcs = [root / n / "obs.h5" for n in job["from"]]
            out = jdir / "obs.h5"
            cmd = [expand(man["python"]), str(HERE / "dqmc_post.py"), "extrapolate"] + [str(x) for x in srcs] + ["--out", str(out)]

            def extrapolated(out=out, srcs=srcs):  # redone when a source was reduced again
                return out.exists() and all(x.exists() and x.stat().st_mtime <= out.stat().st_mtime for x in srcs)

            tasks.append(Task(name, cmd, 1, extrapolated, logs / f"{name}.log", after=[f"{n}/reduce" for n in job["from"]]))
        elif job["type"] == "ladder":
            cfg = {**job["config"], "tag": name, "work_root": str(root)}
            cpath = root / f"{name}.config.json"
            cores = job.get("cores", 6)
            cmd = [expand(man["dga_python"]), str(HERE / "ladder_run.py"), str(cpath)]
            t = Task(name, cmd, cores, lambda d=jdir: (d / "summary.json").exists(), logs / f"{name}.log",
                     env={"DGA1_NCORES": str(cores), "DGA1_WORK": str(root)}, mem=job.get("mem_GB", 0.0),
                     after=job.get("after", []))
            t.config_file = (cpath, cfg)
            tasks.append(t)
        elif job["type"] == "ed":
            out = jdir / "obs_ed.h5"
            cores = job.get("cores", 2)
            cmd = [expand(man["python"]), str(HERE / "thermal_ed.py"), "--lx", str(job["lx"]), "--ly", str(job["ly"]),
                   "--u", str(job["U"]), "--beta", str(job["beta"]), "--out", str(out), "--cache", str(root / "ed_cache")]
            for k in ("mu", "nbos", "nfer"):
                if k in job:
                    cmd += [f"--{k}", str(job[k])]
            tasks.append(Task(name, cmd, cores, lambda o=out: o.exists(), logs / f"{name}.log",
                              env={k: str(cores) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
                              mem=job.get("mem_GB", 0.0)))
        else:
            raise ValueError(f"unknown job type {job['type']}")
    return tasks


class Campaign:
    def __init__(self, man: dict):
        self.man = man
        self.root = Path(expand(man["root"]))
        (self.root / "logs").mkdir(parents=True, exist_ok=True)
        self.slots = core_slots(parse_cpus(man["cpus"]))
        self.max_tasks = man.get("max_tasks", len(self.slots))
        self.ceiling = 3600.0 * man["core_hour_ceiling"]
        self.mem_total = man.get("memory_total_GB", float("inf"))
        self.ledger_path = self.root / "ledger.json"
        self.ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else {"tasks": {}}
        self.tasks = build_tasks(man)
        self.stop_signal = None

    def used(self) -> float:
        """Core-seconds of finished and running tasks, all invocations."""
        now = time.time()
        return sum(self.ledger["tasks"].values()) + sum((now - t.t_start) * t.cores for t in self.tasks if t.state == "running")

    def save(self) -> None:
        now = time.time()
        snap = dict(self.ledger["tasks"])
        for t in self.tasks:
            if t.state == "running":
                snap[t.name] = snap.get(t.name, 0.0) + (now - t.t_start) * t.cores
        out = {"tasks": snap, "core_hours_total": sum(snap.values()) / 3600.0, "core_hour_ceiling": self.man["core_hour_ceiling"],
               "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "state": {t.name: t.state for t in self.tasks}}
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=1))
        tmp.replace(self.ledger_path)

    def start(self, t: Task, free: list[int]) -> None:
        t.slots = [free.pop(0) for _ in range(t.cores)]
        cpus = ",".join(str(c) for s in t.slots for c in self.slots[s])
        if hasattr(t, "config_file"):
            t.config_file[0].write_text(json.dumps(t.config_file[1], indent=1))
        env = {**os.environ, **{k: expand(v) for k, v in self.man.get("env", {}).items()},
               "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **t.env}
        t.logf = open(t.log, "a")
        t.logf.write(f"\n# {time.strftime('%Y-%m-%dT%H:%M:%S')} start on CPUs {cpus}: {' '.join(t.cmd)}\n")
        t.logf.flush()
        t.proc = subprocess.Popen(["taskset", "-c", cpus] + t.cmd, stdout=t.logf, stderr=subprocess.STDOUT, env=env,
                                  cwd=t.cwd, start_new_session=True)
        t.t_start, t.state = time.time(), "running"

    def finish(self, t: Task, state: str) -> None:
        self.ledger["tasks"][t.name] = self.ledger["tasks"].get(t.name, 0.0) + (time.time() - t.t_start) * t.cores
        t.state, t.proc = state, None
        t.logf.close()

    def stop_all(self, why: str) -> None:
        running = [t for t in self.tasks if t.state == "running"]
        for t in running:
            try:
                os.killpg(t.proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        deadline = time.time() + 30
        for t in running:
            try:
                t.proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(t.proc.pid, signal.SIGKILL)
                t.proc.wait()
            self.finish(t, f"stopped ({why})")
        self.save()

    def run(self) -> int:
        signal.signal(signal.SIGTERM, lambda s, f: setattr(self, "stop_signal", s))
        signal.signal(signal.SIGINT, lambda s, f: setattr(self, "stop_signal", s))
        for t in self.tasks:
            if t.done():
                t.state = "complete"
        failed = False
        last_save = 0.0
        while True:
            by_name = {t.name: t for t in self.tasks}
            if self.stop_signal is not None:  # first: systemd stops the tasks along with the driver, they are not failures
                self.stop_all("signal")
                return 5
            for t in self.tasks:
                if t.state == "running" and t.proc.poll() is not None:
                    rc = t.proc.returncode
                    if rc == 0 and "CAMPAIGN_MARKER" in t.env:
                        Path(t.env["CAMPAIGN_MARKER"]).write_text(t.env["CAMPAIGN_MARKER_JSON"])
                    # a ladder run that ends with a recorded finding (exit 3) is complete: summary.json holds it
                    ok = (rc == 0 or (rc == 3 and t.done())) and t.done()
                    self.finish(t, "complete" if ok else f"failed (exit {rc})")
                    failed |= not ok
                    print(f"{time.strftime('%H:%M:%S')} {t.name}: {t.state}; {self.used() / 3600:.2f} core-hours used", flush=True)
            if self.used() >= self.ceiling:
                print(f"core-hour ceiling {self.man['core_hour_ceiling']} reached: stopping all tasks", flush=True)
                self.stop_all("core-hour ceiling")
                return 4
            running = [t for t in self.tasks if t.state == "running"]
            busy = {s for t in running for s in t.slots}
            free = [i for i in range(len(self.slots)) if i not in busy]
            mem = sum(t.mem for t in running)
            started = 0
            for t in self.tasks:
                if t.state != "pending" or len(running) >= self.max_tasks:
                    continue
                deps = [by_name[n].state for n in t.after]
                if any(s.startswith(("failed", "stopped")) for s in deps):
                    t.state = "skipped (dependency failed)"
                    continue
                if any(s != "complete" for s in deps) or t.cores > len(free) or mem + t.mem > self.mem_total:
                    continue
                self.start(t, free)
                started += 1
                running.append(t)
                mem += t.mem
                print(f"{time.strftime('%H:%M:%S')} {t.name}: started on slots {t.slots}", flush=True)
            if not any(t.state in ("running", "pending") for t in self.tasks):
                break
            if not running and not started:  # pending tasks that can never start (cores or mem_GB beyond the campaign's)
                print("pending tasks cannot start: " + ", ".join(t.name for t in self.tasks if t.state == "pending"), flush=True)
                failed = True
                break
            if time.time() - last_save > 60:
                self.save()
                last_save = time.time()
            time.sleep(2.0)
        self.save()
        print(f"finished: {self.used() / 3600:.2f} core-hours used in total", flush=True)
        return 3 if failed or any(not t.state.startswith("complete") for t in self.tasks) else 0


if __name__ == "__main__":
    man = json.loads(Path(sys.argv[1]).read_text())
    c = Campaign(man)
    if "--status" in sys.argv or "--dry-run" in sys.argv:
        print(f"slots (physical cores): {c.slots}; max tasks {c.max_tasks}; ledger {sum(c.ledger['tasks'].values()) / 3600:.2f} "
              f"of {man['core_hour_ceiling']} core-hours")
        for t in c.tasks:
            print(f"  {'complete' if t.done() else 'pending ':8s} {t.cores} core(s)  {t.name}" + (f"\n      {' '.join(t.cmd)}" if "--dry-run" in sys.argv else ""))
        sys.exit(0)
    sys.exit(c.run())
