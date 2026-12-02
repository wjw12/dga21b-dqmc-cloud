# Zone-boundary spin response on the 4×2 torus

## Numerical estimator

At interaction layer ℓ let sᵢℓ be the discrete spin-channel Hirsch field, and let a² = tanh²λ = 1 − exp(−UΔτ). Summing one Ising variable with its local Boltzmann factor inserts a(n↑ − n↓). Thus at two distinct space-time points the field product divided by 4a² measures the longitudinal spin product. This identity follows from the local operator sum and applies inside the ordered thermal trace. All quantities here use t = 1.

The uncorrected field autocorrelation includes the same-site, same-time term s² = 1. Define Bq(k) as the field Fourier-mode autocorrelation averaged over time origins and divided by the site count. For k > 0, Cq(k) = ⟨Bq(k)⟩/(4a²). At k = 0 use

    Cq(0) = ⟨ Bq(0) − B0(0) + mean_{1 ≤ k < Lτ} B0(k) ⟩ / (4a²).

The first difference cancels the local term exactly for every field history. Total S_z commutes with the kinetic and interaction transfer steps, so its correlation is time independent. Averaging its nonzero lags restores the physical equal-time term, including in the grand canonical ensemble. The two marked spin insertions belong to interaction layers. A convention that inserts spin at a kinetic boundary can differ at finite Δτ. Compare against exact results with matching insertions and bound time-step dependence before a production claim.

At fixed lattice and Δτ the field estimator for each χ is bounded. The nonlinear ratio of noisy sample means can still be unstable. The original threshold on r₃ and E₃ remains relevant. This calculation establishes no tail exponent for the original estimator.

## Physics of the energy proxy

The exact positive-energy Lehmann weights below are fractions of the **static susceptibility**, including the elastic term in the denominator. Lines degenerate to seven decimal places in t are grouped. The summed spectral weights reproduce the stored χ(q,0) to relative tolerance 10⁻⁸.

| Momentum | Dominant transition (t) | Static weight | E₁, E₂, E₃ (t) |
|---|---:|---:|---|
| (π,0) | 2.3287182 | 93.448% | 2.23742, 2.30578, 2.34441 |
| (0,π) | 1.6481500 | 99.795% | 1.64821, 1.64826, 1.64835 |

At (π,0) the line at 0.91305 t carries another 2.512% and lines above 8 t also contribute. The rise of Eₘ with m is a genuine property of this finite-cluster response. E₃ happens to lie 0.67% above the dominant transition here. The rectangular torus has inequivalent axes. This result supplies neither an 8×8 dispersion nor a cuprate magnon calibration.

## Matched finite-step references and fresh pilot

The finite-step trace uses all grand canonical particle sectors and the symmetric Hubbard transfer matrix. Writing A = exp(−ΔτK/2) exp(−ΔτV/2), AᵀA is the interaction-centered transfer, and AAᵀ is the kinetic-centered transfer. SmoQyDQMC 2.0.14 measures its conventional spin correlation between full symmetric propagators, corresponding to the kinetic-centered insertion. The field estimator measures at the interaction-centered insertion. Both curves use the same spline quadrature as the walker. [Exact references](../../../results/a15-exact-transfer.txt)

For the 192, 256 and 384 grids, applying the original quadratic fit to the exact kinetic-layer data with the tabulated QMC errors as weights gives continuum intercept errors of −0.034% for χ₀, −0.0051% for χ₃ and +0.0090% for E₃. The doubled QMC intercepts deviated by +4.76%, +5.35% and +0.78%. At the three steps the QMC χ₀ residuals against the matching finite-step calculation were −1.11, +1.16 and +1.88 reported standard errors. For χ₃ they were −1.34, +1.00 and +2.06. The systematic curvature of the exact extrapolation cannot account for the measured susceptibility discrepancies on this torus. These comparisons do not identify the microscopic or floating-point origin of the original rare bin.

At 256 slices the exact E₃ is 2.36936 t at the interaction layer and 2.37238 t at the kinetic layer. The fresh paired pilot gave 2.490 ± 0.141 t (field) and 2.425 ± 0.136 t (Wick), with errors from four independent walkers. On these 320 bins of 100 sweeps, the largest single-bin share of E₃ variance was 4.56% and 11.48%, respectively. The original diagnostic used bins of 2,500 sweeps. The pilot gives comparable energy precision on matched samples and demonstrates a bounded alternative for the underlying susceptibilities. Four walkers and one time step leave its rare-event performance and time to target unresolved. [Pilot output](../../../results/field-ratio-pilot.txt)

The [registered 256-slice validation](VALIDATION.md) compares fresh trajectories against the exact matched insertions using the original 2,500-sweep bin size. Check the central ratio, absolute precision and largest-bin influence together. Extend the validation to the other steps before opening larger-lattice production. For the magnetic interpretation compare the full set of frequency ratios. Use the exact line decomposition to assess how accurately each effective energy represents a spectral peak.

## Reproduction

Run these programs inside the allocated memory and CPU scope. Use the project's Python environment b.

- `exact.py` enumerates all 256 spin-field histories on a two-site, four-slice dimer and compares the uniform and staggered Cq(k), including the contact, with direct transfer-matrix traces. Maximum absolute discrepancies were 2.2 × 10⁻¹⁶ and 4.4 × 10⁻¹⁶.
- `spectrum.py ~/.cache/dga21b/v1` uses bunny's cached 4×2 Hubbard eigenstates at βt = 9.64.
- `pilot_driver.py /path/to/run.jl` generates a fresh-run-only instrumented copy of the existing Julia walker. It records the auxiliary fields immediately after each sweep. At Lx = 4, Ly = 2, U = 9.9, β = 9.64 and 256 slices, run four walkers with seeds 511001–511004 and alternating hot/Néel starts. Use 2,000 thermalization sweeps, 80 bins of 100 measurements and the default spin field. `read_pilot.py RUN_DIR` compares both estimators on the same samples. It uses the standard cubic-spline transform, forms ratios from pooled means and jackknifes whole walkers. The pilot is an estimator comparison at one time step, outside the registered A15 validation.

- Run `finite_step.py 192 256 384` for the deterministic references. `compare_steps.py results/a15-doubled-time-steps.csv results/a15-exact-transfer.txt` reads the saved tables with paths relative to the unit root.
