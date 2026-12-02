# Independent 256-slice paired validation

Test the numerical estimator on the 4×2 half-filled t-only torus at U/t = 9.9, βt = 9.64, q = (π,0). The field estimator is primary. Wick on the same trajectories is an independently reported comparator. This registration covers this time step only. The earlier A15 outcome stands.

## Allocation

Six fresh independent walkers with seeds 761100 through 766100 in increments of 1000, alternating hot and Néel starts. Each has 2,000 warmup sweeps and 404 bins of 2,500 measurements. Discard the first four bins once per walker, then use all 2,400 retained bins. Read once after completion. No result-dependent extensions or bin removal. The pilot projects an E₃ standard error of roughly 0.43% at this allocation by inverse square-root scaling. Four pilot walkers give limited precision for this projection. Measurement-model error is zero on this matched numerical reference.

Bunny service `dga21b-field-validation-256` uses six physical cores and 8 GiB, with 11 cumulative core-hours for campaign tasks and up to one core-hour for the single-core verdict. The shared QMC ceiling is 320 core-hours and the unit ceiling is 500. The production ledger cap drops from 250 to 238 to reserve this allocation.

## Registered read

Compare χ₀, χ₃, r₃ and E₃ to the saved 256-slice transfer trace for the corresponding insertion. The field and Wick E₃ references are 2.36935724445 t and 2.37238264360 t respectively. Both estimators must reconstruct their correlations at the same snapshots. Check walker completion, field byte counts and ±1 values, unit sign, registered final Green-function stabilization, and agreement of the reconstructed Wick central values with the standard reduction. An invalid input gives protocol failed.

For each estimator compute the ratio of pooled means and its mapped E₃. Use whole-walker delete-one jackknife errors to account for within-walker correlations. Report paired differences, separate start-group estimates, and the full bin-influence diagnostic. Numerical accuracy is judged on E₃, a one-to-one transform of the central ratio on (0,1). Report amplitudes separately. Require finite, physical full and leave-one-out ratios. Count each bin’s share using squared deviations of the delete-one-bin results about their mean.

- Pass requires |E₃ − exact| ≤ 1% of exact and ≤ 3 walker standard errors, a standard error ≤ 1% of exact, a largest single-bin E₃ shift < 1% of the pooled estimate, and a largest individual variance share < 50% for both r₃ and E₃.
- A resolved discrepancy requires |E₃ − exact| > 1% of exact and > 3 walker standard errors with both influence checks satisfied. Other unmet conditions give protocol failed. Three standard errors here is an operational threshold with six independent walkers.
- A field pass supports testing the remaining time grids. Neither verdict authorizes 8×8 production.
