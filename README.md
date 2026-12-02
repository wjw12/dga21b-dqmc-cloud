# DGA2-1B stage-1 DQMC cloud export

This repository contains the cloud-runnable part of the DGA2-1B one-band ladder control unit from the cuprate project: the half-filled, nearest-neighbor Hubbard determinant-QMC production reference at U/t = 9.9 and beta*t = 9.64 on an 8 x 8 periodic lattice.

The exported production work is **stage 1 only**: three time-step sizes (L_tau = 192, 256, 384), six independent walkers each, alternating hot and Néel starts, with the registered thermalization, bin sizes and measurement counts unchanged. The reduction and Trotter extrapolation run automatically after the walkers finish.

This is a CPU workload. The dense matrices are only 64 x 64 and each walker is serial; a GPU is not useful. Parallelism comes from independent walkers.

## Contents

- `units/dga21b-oneband-control/` — unit documentation, gates, DQMC driver, campaign driver and post-processing.
- `units/dga21b-oneband-control/code/Project.toml` and `Manifest.toml` — pinned Julia environment with SmoQyDQMC 2.0.14.
- `make_cloud_manifest.py` — writes a machine-specific campaign manifest.
- `CLOUD_INSTRUCTIONS.md` — exact operating instructions for a cloud execution agent.

## Expected output

A successful run writes:

- `runs/dqmc-stage1/L8_b9p64_lt192/obs.h5`
- `runs/dqmc-stage1/L8_b9p64_lt256/obs.h5`
- `runs/dqmc-stage1/L8_b9p64_lt384/obs.h5`
- `runs/dqmc-stage1/L8_b9p64/obs.h5` — the Trotter-extrapolated stage-1 reference
- `runs/dqmc-stage1/ledger.json` — core-hour accounting
- walker checkpoints, bin files and logs below the same directory

Do not interpret the gate verdict or start the 4 x 4/continuation allocation in the cloud. That decision belongs back in the unit.
