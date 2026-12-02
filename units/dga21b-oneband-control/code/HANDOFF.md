# DGA2-1B step 1 code: handoff

Code for the registered check of [`../README.md`](../README.md) ("Step 1 registration"); thresholds are read from [`../gates.toml`](../gates.toml) and nowhere else. Conventions (χ_m normalization, Σ with the Hartree term, momentum indexing, zone-boundary path) are in the docstring of [`obsfile.py`](obsfile.py).

## Files

| File | Does |
|---|---|
| `obsfile.py` | Common HDF5 observable file (one per method, lattice, U, β), shared conventions, gate-file reader, `combine` (ladder error from box and shell differences). |
| `dqmc_run.jl` | One DQMC walker per process (SmoQyDQMC): time-displaced S^z correlation and Green function, double occupancy, density; one HDF5 file per bin; checkpointed and resumable; extendable by raising `--nbins`. |
| `dqmc_post.py` | `reduce`: bins of all walkers → χ_m(q, iΩ_m), G and Σ(k, iν_n), G(k, β/2), r_m, E_m, spread of ln E_m, jackknife errors at bin size b and 2b, autocorrelation and walker tests. `extrapolate`: the registered Δτ² rule with the p-value fallback. |
| `thermal_ed.py` | Thermal ED of tori up to 8 sites (every (N↑, N↓) sector in full, Lehmann sums): the same observables, exact. |
| `ladder_run.py` | One-band chain DMFT (on the same k-grid) → worm vertex → DGAmore `sp` λ-correction → the same observable file; jackknife over replicas; DMFT seeds and warm start. |
| `compare.py` | Applies G1–G4, S1, S2, the noise rule, the plateau rule, F1–F3 and the DQMC protocol numbers of `gates.toml` to two observable files (`--mode gate`), or V1 (`--mode v1`). |
| `campaign.py`, `launch_campaign.sh` | Manifest driver as a detached, memory-capped systemd user service: CPU set, core-hour ceiling counting running tasks, resumable. |
| `checks/` | `check_u0.py`, `check_ed.py`, `check_hopping.py`, `check_resume.py`: the code checks below. |
| `configs/` | `manifest_template_bunny.json` (DQMC and ED of the registered lattices, β, L_τ, six walkers with alternating hot and Néel starts; statistics are the README's starting allocation; production ladder jobs, a main run with box, shell and loop partners on the study's loops, are added from the README's A8 and A12), the manifests and ladder configs of the checks and timings below. |

## Commands

Paths on bunny: `JL=~/workspace/superconductor/.compute/envs/julia/bin/julia`, `PY=~/workspace/superconductor/.compute/envs/b/bin/python`, `DPY=~/.cache/dga1-venv/bin/python`; the ladder needs `DGA_C_ENV=~/workspace/superconductor/.compute/c-env DGA_VENV_DIR=~/.cache/dga1-venv DGA1_NCORES=<ranks>`. Every command below is run under the memory cap of the guide.

```
# one walker (the campaign driver starts these)
$JL dqmc_run.jl --out RUN --walker 1 --seed 1001 --L 8 --U 9.9 --beta 9.64 --ltau 192 --ntherm 2000 --nbins 400 --binsize 50
# all walkers of RUN -> observable file; three L_tau -> extrapolated file
$PY dqmc_post.py reduce RUN --out RUN/obs.h5 [--skip-bins K] [--rebin R]
$PY dqmc_post.py extrapolate A/obs.h5 B/obs.h5 C/obs.h5 --out X/obs.h5
# thermal ED (2 x 2: seconds; 4 x 2: about 10 minutes and 3 GB the first time, then cached)
$PY thermal_ed.py --lx 4 --ly 2 --u 9.9 --beta 9.64 --cache CACHE --out ed.h5
# ladder (resumable by stage); then the registered error from a second box and a second shell
$DPY ladder_run.py CONFIG.json
$PY obsfile.py combine --main big/obs_ladder.h5 --box smaller_box/obs_ladder.h5 --shell smaller_shell/obs_ladder.h5 --out lad.h5
# gates (exit 0 pass, 1 miss or flag, 2 protocol failed, 64 gates file incomplete); V1
$PY compare.py --reference dqmc_extrapolated.h5 --test lad.h5 --out verdict.json
$PY compare.py --mode v1 --reference ed.h5 --test dqmc_extrapolated.h5 --out v1.json
# a manifest as a detached capped unit; state; stop
bash launch_campaign.sh configs/manifest_template_bunny.json $PY
$PY campaign.py MANIFEST.json --status        # or --dry-run to print every command
systemctl --user stop <manifest name>
# code checks
$PY checks/check_ed.py --sizes 2x2,4x2 --cache CACHE
$PY checks/check_u0.py RUN_U0 [...]
$PY checks/check_hopping.py RUN
$PY checks/check_resume.py $JL OUT
```

## Code checks

All four pass. The DQMC checks were repeated after the last change of `dqmc_run.jl`.

| Check | Result |
|---|---|
| (a) U = 0: DQMC + post-processing against free χ₀ and G (`check_u0.py`; 2 × 2, 4 × 2, 4 × 4; β = 3 and 9.6; raw and symmetrized) | Pass. Samples C(q, τ), g(k, τ), g(k, β/2) equal the free functions to ≤ 2 × 10⁻¹⁴. Transforms: χ_m relative deviation 2.8 × 10⁻⁴ (Δτ = 0.1) and 1.2 × 10⁻⁵ (Δτ = 0.05); G 4.6 × 10⁻⁴ and 1.6 × 10⁻⁵; observed order 4.6 (χ) and 4.9 (G), all below Δτ². Density off 1 by ≤ 8 × 10⁻¹⁵. |
| (b) 2 × 2 torus, U/t = 9.9, βt = 9.64: DQMC, L_τ = 96, 128, 192, six walkers × 100 000 measurements each, extrapolated, against thermal ED (`compare.py --mode v1`) | Pass: every element within 3σ. Largest deviation from ED in units of σ: χ_m 1.30 over the eight elements at (π, 0) and (π, π), m = 0–3 (errors 0.8–2.0 %; χ_m(π, π; 0) = 3.227 ± 0.048 against 3.208, χ_m(π, 0; 0) = 0.2681 ± 0.0028 against 0.2706); double occupancy 0.0 (0.05864 ± 0.00013 against 0.058636); Im Σ(π, 0; iν₀) 1.25 (−40.50 ± 0.32 against −40.91); Σ(0, 0; iν₀) 0.2 in both parts; E₃(π, 0) 1.63 (2.348 ± 0.032 against 2.295). No element fell below the registered p-value (smallest 0.06); plateau numbers of the gated elements ≤ 0.05; δG ≤ 2 × 10⁻⁶; 0.8 core-hours. The registered V1 also asks for a deviation ≤ gate/3 and reads "fail" on two elements for lack of statistics: E₃(π, 0) (2.3 % off, 1 % allowed) and Im Σ (0.007t allowed). G1 and G3 pass both conditions. The seeds are those of an earlier run made before the last driver change (largest pulls then 0.96, 0.14, 1.24, 1.46), so the two runs are not independent. |
| (b′) hopping matrix of those runs against the lattice sum and the ED matrix (`check_hopping.py`, V1_hopping_matrix) | Pass: largest deviation ≤ 7 × 10⁻¹⁶ on 2 × 2, 4 × 2 and 4 × 4. |
| (c) thermal ED (`check_ed.py --sizes 2x2,4x2`) | Pass. Ground energy 2 × 2: −3.711897632618 (`ed3.hubbard` 3 × 10⁻¹⁵, `kron.lowest` 7 × 10⁻¹⁵); 4 × 2: −6.163318055582 (1 × 10⁻¹³, 9 × 10⁻¹⁵). Lehmann sum rules (spectral norm, first moment, local moment) ≤ 1 × 10⁻¹². V0 items at both β on both tori: χ_xx = χ_zz to 6 × 10⁻¹⁴ of max χ, C(q, 0) = S(q) to 4 × 10⁻¹⁶, direct S(q) to 1.4 × 10⁻¹³, χ(q = 0, m > 0) below 10⁻³⁴, discarded thermal weight ≤ 1.1 × 10⁻¹³. U = 0 limits ≤ 8 × 10⁻¹⁵. |
| (d) ladder end to end on 4 × 4 at U/t = 9.9, βt = 9.64 (box [8, 10, 30], 3 replicas) | Runs, no finding (λ root found, Σ causal). Also end to end on 8 × 8 at βt = 9.64 and, warm-started from it, at 19.28 (box [20, 30, 100], 6 replicas). Numbers under "Observations". |
| (d′) ladder at weak coupling against the stored validation (32 × 32, U = 2t, βt = 10, box 30/30/200; this chain with its own DMFT) | Agrees: Im Σ(π, 0; iν₀) −0.0929 ± 0.0016 (stored −0.0939 ± 0.0006), Im Σ(π/2, π/2; iν₀) −0.0581 ± 0.0012 (−0.0590), λ 0.1252 ± 0.0018 (0.1242), μ 0.99984 (0.99998), impurity double occupancy 0.20280 ± 0.00018 (0.20301), Galitskii–Migdal double occupancy 0.19707 ± 0.00027 (0.19638 ± 0.00006; 0.35 %, 2.5σ of the replica-only error, which leaves out the DMFT noise all replicas share). |
| Resume (`check_resume.py`) | Pass: a walker killed with SIGKILL after bin 8 of 30 and started again writes the same 30 bins as an uninterrupted walker, bit for bit (1260 datasets, largest difference 0). |
| Campaign driver | Core-hour ceiling stops the tasks with the running ones counted (exit 4); `systemctl --user stop` records running tasks as stopped and saves the ledger; a relaunch skips finished tasks and resumes walkers. |

## Cost and memory on bunny

DQMC, one walker per process, six processes at once on the six cores, U/t = 9.9 (the executor's reference run, two walkers, shared the machine, so the times scatter by up to a factor of two):

| L | βt | L_τ | s per sweep | s per measurement | rebuild at a bin end (s) | n_stab reached | peak RSS (GB) |
|---|---|---|---|---|---|---|---|
| 2 | 9.64 | 96–192 | 0.0012–0.0014 | 0.0014–0.0017 | < 0.01 | 8 | 1.1–1.2 |
| 4 | 9.64 | 192 | 0.0042 | 0.0055 | < 0.01 | 8 | 1.2 |
| 4 | 19.28 | 384 | 0.008–0.009 | 0.0105 | < 0.01 | 8 | 1.2 |
| 8 | 9.64 | 96 | 0.049 | 0.053 | 0.2 | 5 | 1.2 |
| 8 | 9.64 | 192 | 0.091 | 0.090 | 0.4 | 7–8 | 1.2 |
| 8 | 19.28 | 192 | 0.096 | 0.101 | 0.4 | 5 | 1.2 |
| 8 | 19.28 | 384 | 0.17–0.30 | 0.17–0.31 | 0.8 | 8 | 1.1 |
| 12 | 9.64 | 192 | 0.69–0.75 | 0.69 | 2.0 | 7–8 | 1.4 |
| 12 | 19.28 | 384 | 1.5–2.5 | 1.5–2.2 | 4 | 5–7 | 1.7 |

- One measurement cycle is one sweep plus one measurement, so a walker costs `ntherm × sweep + nbins × (binsize × (sweep + measurement) + rebuild)`, plus about half a minute of start-up (compilation) per process. With bins of 50 the rebuild adds under 5 %.
- Manifest template as it stands (L = 8 and 4, both β, three L_τ, six walkers, 60 000–120 000 measurements per L_τ): 35–45 core-hours for L = 8 and under 2 for L = 4. L = 12 at the same statistics would cost about 300 core-hours and 1.8 GB per walker (the template's `mem_GB` of 1.3 is for L ≤ 8).
- Statistics reached on the 2 × 2 torus with 600 000 measurements per L_τ after extrapolation: χ_m ±0.8–2 %, E₃ ±1.4 %, E₂ ±2.3 %, E₁ ±7 %, double occupancy ±0.2 %, Im Σ(π, 0; iν₀) ±0.33t (0.8 %). The short L = 8 timing runs (80 measurements, not thermalized) give errors of χ_m(π, 0) per measurement of the same size as on 2 × 2, so χ_m at the zone boundary does not self-average; that is one crude point, and the first L = 8 chunk should replace it.
- `dqmc_post.py reduce`: 2.6 s and 0.13 GB for 1200 bins of 2 × 2. It holds all bins in memory, at least bins × L² × (L_τ + 1) × 32 bytes: 1 GB for 1200 bins of L = 8, L_τ = 384 before working copies (not measured at that size).
- Thermal ED: 2 × 2 two seconds; 4 × 2 about 10 minutes on two cores and 3 GB for the eigen-decomposition (1.3 GB cache file), then a few minutes per β.

Ladder, six MPI ranks (core-seconds = wall × 6):

| Run | DMFT | 1p worm | 2p worm | DGAmore (all + leave-one-out) | total | DGAmore peak RSS |
|---|---|---|---|---|---|---|
| 4 × 4, U = 9.9, βt = 9.64, box [8, 10, 30], 3 replicas × 2 × 10⁶ | | | | 12–18 s wall per run | 790 | 0.4–0.8 GB |
| 8 × 8, U = 9.9, βt = 9.64, box [20, 30, 100], 6 replicas × 2 × 10⁶, DMFT 15 × 2 × 10⁵ | 168 | 195 | 849 | 591 (14 s wall per run) | 1800 | 1.2 GB |
| same at βt = 19.28, warm start | 249 | 210 | 792 | 603 | 1880 | 1.2 GB |
| 32 × 32, U = 2, βt = 10, box [30, 30, 200], 6 replicas × 5 × 10⁶, DMFT 20 × 4 × 10⁵ | 1425 | 591 | 3910 | 676 (16 s wall per run) | 6650 | 1.3 GB |

The worm stages scale with the sample numbers; the template's 2 × 10⁷ per replica is about 3 core-hours per ladder run, and each box or shell variant is a run of its own. The ladder runs were capped at 7 GB in total; only DGAmore's peak was recorded.

## Outputs of the checks

On bunny under `~/.cache/dga21b/dev`: `v1/` (check (b): runs, `ed_2x2_b9p64/obs_ed.h5`, extrapolated `v1_2x2_b9p64/obs.h5`, `v1_verdict.json`), `v1_before_rebuild/` (the earlier run), `timing/` (DQMC timing runs; unit `dga21b-code-timing`), `ladder/` (`check_4x4_*`, `check_2x2_*`, `check_weak_32x32_U2_b10`, `timing_8x8_*`, each with `summary.json` and `obs_ladder.h5`), `logs/`. On WSL under the same path: the U = 0 runs, the ED cache and the logs of `check_ed.py`, `check_u0.py` and `check_resume.py`.

## Choices made under ambiguity

Conventions
- χ_m = 2 ∫dτ e^{iΩτ} ⟨S_z(q, τ) S_z(−q, 0)⟩/N (DGAmore's magnetic channel); Σ includes the Hartree term U n/2; μ = U/2.
- A torus direction of length 2 has doubled hopping (the two bonds between the same pair of sites add), in the DQMC driver (`t_mean = 2`, because SmoQyDQMC assigns instead of adding), in the ED and in the ladder's k-grid. `check_hopping.py` tests the DQMC matrix.
- Early WSL checks used βt = 9.6; everything on bunny uses 9.64.

DQMC
- One walker per process, queued by the campaign driver, in place of threads of one process: a walker can then be stopped, resumed and extended alone. The README's sentence on threads describes the same statistics.
- Symmetric Trotter splitting, exact exponential of the hopping matrix (no checkerboard), Hirsch spin-channel field, even L_τ. One sweep = one reflection update + one local sweep; a measurement after every sweep (`--nupdates` changes that).
- `--dgmax` defaults to 10⁻⁶, stricter than the registered 10⁻⁵ at the end; the stabilization interval starts at 8 and shortens itself.
- Field-derived state (propagators, stabilization factors, G) is rebuilt from scratch at every bin end and every `binsize` thermalization sweeps; checkpoints are written only there. This is what makes a resumed walker bit-identical.
- Spin correlations from the zz estimator only. The transverse estimator (`--spinx 1`) is 5–10 times noisier at U/t = 9.9 with heavy tails, and was not used.
- τ integrals: exact integral of the not-a-knot cubic spline (O(Δτ⁴)); the quadrature error is estimated from every second sample and written beside each quantity.
- Symmetrization on by default: τ → β − τ, lattice point group, particle-hole (only when the run is at half filling). Violations before symmetrizing are in the file's `info` (largest in the 2 × 2 runs: 3.8σ over about 800 elements).
- Jackknife over the pooled bins of all walkers, at the bin size given and at twice that; `<name>_plateau = |err(2b)/err(b) − 1|` per element. The registered plateau tolerance is applied to that number, two-sided, per gated element.
- Extrapolation: weighted fit Q₀ + aΔτ² per element; where the three-point p-value is below the registered minimum the smallest-Δτ value is kept and |Q₀ − Q(Δτ_min)| is its Trotter systematic. Complex quantities are treated per real and imaginary part. E_m, r_m and the spread of ln E_m are extrapolated as quantities of their own (not recomputed from the extrapolated χ_m).
- Error of an element in `compare.py` = √(statistical² + quadrature² + Trotter systematic²).

Gates (`compare.py`)
- Outcome order: miss (a gated G1–G4 element misses, or a flag is raised), else protocol failed (noise rule, plateau rule or a DQMC protocol number), else pass. An element whose error exceeds gate/3 reads "protocol failed" whatever its difference; the element record keeps the difference and both errors.
- G2: per momentum the gated m is the one with the smallest relative error of E_m in the DQMC file; against ED every m is gated.
- F1 is evaluated on every stored positive frequency of the ladder Σ (3σ), on χ_m ≤ 0 and on r_m outside (0, 1) or not decreasing in m, without error bars on the χ and r tests; q = 0 is left out. F3 is evaluated per m and raised if any m satisfies it.
- S2 uses G(k, β/2) directly: DQMC measures it (even L_τ); the ladder sums its Σ on the stored frequencies with the atomic-limit tail subtracted (tested to 10⁻⁸ on exact functions).
- V1 counts the two conditions separately and reports the largest |DQMC − ED|/σ per gate.
- Lattices without a registered momentum list (the tori) use the fallback lists stated in `compare.py`'s docstring.
- DQMC protocol numbers (walkers, bins per walker, thermalization, δG at the end, completeness) are read from the DQMC file's provenance.

Ladder
- μ = U/2 fixed, no density search in DMFT; DGAmore re-solves μ and the value is recorded. `ph_symmetrize` (default on) imposes Re Σ_imp = U/2 before DGAmore and records the measured deviation.
- DMFT seeds: "metal" (Σ = 0), "atomic" (Σ = U/2 + U²/4/(iν)), or `dmft_readold` (the cooling path: last Σ of another run mapped onto the new Matsubara grid by w2dynamics).
- The ladder error in the observable file is the jackknife over replicas; `obsfile.py combine` adds the box and shell differences in quadrature as registered. The replicas share one DMFT solution, so DMFT noise is not in the jackknife.
- Double occupancy by Galitskii–Migdal as registered; the impurity value is in `summary.json`.

Other
- ED drops initial states with Boltzmann weight below 10⁻¹⁴ of the partition sum and reports the dropped weight.
- Campaign: a task occupies whole physical cores; core-hours are wall time × cores given; a multi-core task waits for free slots without a reservation, so put ladder jobs first or run them in a manifest of their own.
- Development outputs are in `~/.cache/dga21b/dev` on both machines; the code worktree on bunny is `~/workspace/sc-dga21b`.
- `origin/unit/dga21b` was merged once, at the commit that added `gates.toml`; later commits of that branch are not merged here.

## Weak spots for the reviewer

- Ergodicity at βU = 95 and 191: the reflection update is accepted at about 10⁻⁴ per sweep on 2 × 2 once thermalized. Agreement with ED is shown on 2 × 2 at βt = 9.64 only; nothing checks L = 8 or βt = 19.28 except walker-to-walker agreement, which `reduce` reports.
- Walker spread: in the 2 × 2 run at L_τ = 192 the six walker means of χ_m(π, π; 0) scatter 1.9 times more in variance than their errors predict (0.3–0.9 at the other L_τ; about 10 % chance with six walkers). Errors grow by 1.0–1.2 under further binning.
- Im Σ: the 2 × 2 run reaches ±0.33t on Im Σ(π, 0; iν₀) ≈ −41t with 600 000 measurements. G4 and V1 need ±0.007t (gate/3 of 0.02075t), four orders of magnitude more statistics. As registered, G4 can only read "protocol failed" at this U.
- V1 for G2 needs E_m to 1 %; the run above reaches 1.4 % on the best m, so V1 as registered needs roughly ten times its statistics (about 15 core-hours on 2 × 2), and more on 4 × 2.
- Plateau rule: with N blocks the ratio err(2b)/err(b) scatters by about 1/√N, so the 0.2 tolerance triggers by chance on some elements unless there are several hundred blocks; with the registered minimum of 20 bins per walker (120 blocks) expect false "protocol failed" entries.
- F1's χ and r tests carry no error bars: ladder χ_m at m ≥ 1 is of the size of its noise at the statistics tried (see below), so "r not decreasing" or "χ_m ≤ 0" can be raised by noise.
- Ladder box and shell convergence was not studied; [8, 10, 30] is too small for anything but a plumbing test and [20, 30, 100] is untested against a larger box.
- DMFT at U/t = 9.9 did not converge in 15 iterations of 2 × 10⁵ measurements: Im Σ_imp(iν₀) moves by 3t between iterations at βt = 9.64 and by 7t at 19.28, where G_imp and G_loc differ by 25 % at the lowest frequencies. The registered 0.002t criterion on Im Σ_imp(iν₀) ≈ −24t to −60t is far below the CT-HYB noise there.
- On 4 × 4 the metal and atomic seeds gave different ladder Im Σ(π, 0; iν₀) (−34 and −51) after 12 iterations; unconverged DMFT and coexistence were not separated.
- Ladder noise at 2 × 10⁶ samples per replica on 8 × 8: double occupancy ±12 %, Im Σ(iν₀) ±4.5 %, χ_m(m ≥ 1) ±0.02 absolute, imaginary parts of χ_m up to 0.09 (zero by symmetry); gate/3 is 0.67 % for the double occupancy. Which stage dominates (DMFT Σ, 1p or 2p worm) was not separated.
- The ladder was not run on a rectangular grid (4 × 2).
- Jackknife over 3–6 replicas has a wide error on the error.
- DQMC measurements cost as much as a sweep; nothing was tuned (`--nupdates`, bin size).
- `reduce` memory grows with the number of bins (see above); `--rebin` does not reduce what is read.
- The driver holds no reservation for multi-core tasks behind one-core tasks.

## Escalation triggers

- Non-causal ladder Σ (F1). Seen already on the 2 × 2 torus: Im Σ(π, π; iν₀) = +0.48, 20σ, with λ = 1.77, the known failure on tiny clusters. Not seen on 4 × 4 or 8 × 8.
- No root of the λ-correction: `ladder_run.py` exits with code 3 and writes `finding.json`. Not seen at U/t = 9.9 so far.
- DMFT not converging, or two solutions (seed dependence) at U/t = 9.9: see the weak spots; this decides what the "ladder result" is before any gate is read.
- DQMC instability at large βU: `n_stab` falling below about 4, `dG_worst` above 10⁻⁵, walkers disagreeing beyond their errors (`reduce` prints the walker test), or a mean sign other than 1. None seen; δG stayed below 2 × 10⁻⁶ and n_stab at 5–8 up to L = 12, βt = 19.28.

## Observations from the check runs

Low statistics, small boxes, unconverged DMFT: these are not results of the unit.

- 2 × 2 thermal ED, βt = 9.64: χ_m(π, π; 0) = 3.208, χ_m(π, 0; 0) = 0.2706, r₁(π, 0) ≈ 0.9, double occupancy 0.05864, Im Σ(π, 0; iν₀) = −40.9.
- Ladder 8 × 8, βt = 9.64: λ = 0.756 ± 0.003, χ_m(π, π; 0) = 162 ± 1, χ_m(π, 0; 0) = 0.971 ± 0.003, χ_m(zone boundary, m = 1–3) = −0.01 to 0.03 ± 0.02 (r_m ≈ 0, against 0.9 in the 2 × 2 ED), Im Σ(iν₀) = −39.8 ± 1.8 and equal at (π, 0), (3π/4, π/4), (π/2, π/2) to 0.05, G(k, β/2) = 0.0019 (gapped), Galitskii–Migdal double occupancy 0.014 ± 0.002 (impurity 0.0243).
- Ladder 8 × 8, βt = 19.28 (cooling): λ = 1.017 ± 0.003, χ_m(π, π; 0) = 347 ± 6, χ_m(π, 0; 0) = 0.838, Im Σ(iν₀) = −71.7 ± 3.1, double occupancy 0.012 ± 0.002.
- Ladder 4 × 4, βt = 9.64, box [8, 10, 30]: λ = 1.02, χ_m(π, π; 0) = 32, r₁(π, 0) ≈ 0.03.
- In all of them the static DMFT ladder susceptibility before the λ-correction is negative at some momenta (both temperatures are below the DMFT Néel temperature).
