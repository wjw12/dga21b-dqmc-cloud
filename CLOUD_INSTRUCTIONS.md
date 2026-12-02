# Instructions for the cloud execution agent

Execute the DGA2-1B stage-1 DQMC production run. This is CPU work, not GPU work. Do not attach or optimize for a GPU: every walker is a serial Julia process using dense 64 x 64 matrices, so GPU latency makes it a poor fit.

## 1. Machine choice

Preferred: at least 32 vCPUs and 32 GiB RAM. Better if inexpensive: 64 vCPUs and 64 GiB RAM. The run needs only 18 concurrent walkers, each about 1.3 GiB, so excess CPU does not reduce the critical path. Expected wall time is roughly 6-9 hours on recent x86 cores, plus installation; the L_tau = 384 walkers are the critical path.

Use an x86_64 Linux VM with outbound network access. Do not use an ARM VM.

## 2. Install software

Install:

- Julia 1.13.4 exactly if possible; otherwise the closest available 1.13.x
- Python 3.11 or newer
- Python packages: `numpy`, `scipy`, `h5py`
- standard Linux utilities: `git`, `taskset`, `tmux` or `systemd-run`

No compiler, MPI installation, GPU driver, CUDA toolkit, or extra solver is needed.

Clone this repository and enter it:

```sh
git clone https://github.com/wjw12/dga21b-dqmc-cloud.git dga21b-cloud
cd dga21b-cloud
```

Create and use a Python virtual environment:

```sh
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install numpy scipy h5py
```

Instantiate the pinned Julia environment:

```sh
cd units/dga21b-oneband-control/code
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
cd ../../..
```

## 3. Smoke test (do not skip)

Run a tiny non-production plumbing check. It is not part of the result and may be deleted afterwards:

```sh
rm -rf /tmp/dga21b-smoke
JULIA_PROJECT="$PWD/units/dga21b-oneband-control/code" JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
julia units/dga21b-oneband-control/code/dqmc_run.jl \
  --out /tmp/dga21b-smoke --walker 1 --L 4 --U 9.9 --beta 9.64 --ltau 16 \
  --seed 1 --ntherm 2 --nbins 1 --binsize 2 --checkpoint-min 0
cat /tmp/dga21b-smoke/w-1/status.toml
```

The smoke test succeeds when `status.toml` contains `complete = true`. Then continue.

## 4. Generate and inspect the production manifest

```sh
.venv/bin/python make_cloud_manifest.py
.venv/bin/python units/dga21b-oneband-control/code/campaign.py cloud-manifest.json --dry-run
```

Inspect the output. It must show 18 one-core DQMC walker tasks: six walkers at each of L_tau 384, 256 and 192. It must not include ladder jobs, ED jobs, 4 x 4 jobs, or doped jobs.

If `max tasks` is below 18 because the VM has fewer physical cores, the run is still valid but slower. If memory is below 24 GiB, use a larger VM; do not work around it by reducing walkers, bins or measurements.

## 5. Run production

Preferred when user systemd is available:

```sh
units/dga21b-oneband-control/code/launch_campaign.sh cloud-manifest.json "$PWD/.venv/bin/python"
```

Monitor with:

```sh
systemctl --user status dga21b-dqmc-stage1-cloud
journalctl --user -u dga21b-dqmc-stage1-cloud -f
.venv/bin/python units/dga21b-oneband-control/code/campaign.py cloud-manifest.json --status
```

If user systemd is unavailable, run it inside tmux instead:

```sh
mkdir -p runs/dqmc-stage1/logs
tmux new-session -d -s dga21b \
  "cd '$PWD' && .venv/bin/python units/dga21b-oneband-control/code/campaign.py cloud-manifest.json 2>&1 | tee runs/dqmc-stage1/logs/campaign-console.log"
tmux attach -t dga21b   # optional; detach with Ctrl-b d
```

The campaign is resumable. If the VM or driver stops, rerun the same command; do not delete `runs/dqmc-stage1`.

## 6. Completion criteria

The run is complete only when all of these exist:

```text
runs/dqmc-stage1/L8_b9p64_lt192/obs.h5
runs/dqmc-stage1/L8_b9p64_lt256/obs.h5
runs/dqmc-stage1/L8_b9p64_lt384/obs.h5
runs/dqmc-stage1/L8_b9p64/obs.h5
runs/dqmc-stage1/ledger.json
```

Also check that the campaign exit status is 0 and that every walker’s `status.toml` says `complete = true`.

## 7. What not to do

- Do not reduce `ntherm`, `nbins`, `binsize`, walker count, or the three L_tau values.
- Do not enable experimental solver flags or copy the separate Intel performance branch. That branch is not part of this export.
- Do not use a GPU.
- Do not run the 4 x 4 lattice, the low-temperature production, ladder/DMFT, or any continuation allocation.
- Do not compute or inspect a ladder-versus-DQMC gate verdict in the cloud.
- Do not publish the raw run output back to the public repository.

## 8. Report back

When finished, report:

1. whether the completion criteria passed;
2. total wall time and `core_hours_total` from `runs/dqmc-stage1/ledger.json`;
3. any failed or resumed tasks;
4. the paths of the four `obs.h5` files, `ledger.json`, and `runs/dqmc-stage1/logs/`;
5. a compressed archive of `runs/dqmc-stage1` if the platform supports artifact download.

Preserve the archive exactly; the owner will copy it back into the private research repository for analysis.
