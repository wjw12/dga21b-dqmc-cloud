# DGA2-1B · One-band ladder control

Which ladder results survive when explicit oxygen physics is removed? Run the same chain on the one-band La₂CuO₄ Hamiltonian from the same source, with nothing retuned to doped data. This is a control only: it is never combined with three-band rows in a score (`RESEARCH_OBJECTIVES.md`). Layer: numerics and model. Advisor input: [advice](../../lead/advice/2026-11-28-gpt6pro-ladder-followup.md), §1 and §3.2.

Decision it settles: whether DGA1's three-band finding that the non-local density ladder lowers λ_d by 39% at 580 K ([validation status](../../solvers/ladder-dga/README.md#validation-status)), and the channel ranking on cooling from [DGA2-C](../dga2c-cooling-p0125/), are specific to oxygen or generic to the ladder's density channel at this coupling. A generic result removes that support from the oxygen-charge lines ([CH1](../ch1-orbital-charge-channels/), [P1X](../p1x-valence-mode-test/)). Its outputs on the same observables are also the matched one-band baseline against which `RESEARCH_OBJECTIVES.md` (Baselines) compares three-band claims.

## Result

Pending.

## Recommended 8 × 8 DQMC configuration

For the half-filled, nearest-neighbor, spin-field step-1 walker, use single-spin propagation, static hopping reuse and separable kinetic multiplication. Run one Julia process per physical core with one Julia and one BLAS thread. Build the shared library on each host. The implementation, accuracy checks and paired Intel timings are on the [performance branch](https://github.com/wjw12/superconductor/tree/fcacb451e/units/dga21b-oneband-control/code/perf). From that revision’s unit `code/` directory, with `JL` pointing to the pinned Julia wrapper:

```sh
g++ -O3 -march=native -fPIC -shared perf/separable.cpp -o /tmp/dga-separable.so
export DGA_SEPARABLE_LIB=/tmp/dga-separable.so JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$JL" -L perf/separable_hopping.jl dqmc_run.jl --single-spin 1 --static-hopping 1 "$@"
```

Pass the original manifest's walker arguments through `"$@"`, including its seed, start, time slices and sampling allocation. The deployment comparison on bunny uses six walkers inside the existing 8 GiB total cap. Production eligibility still follows the unit's validation gates. The full La hopping table, doped calculations and density-field validation use their own solver paths.

## Hamiltonian

`hirayama2018` La one-band, Tables S.18–S.19, as tabulated in [`params.json`](../../theories/approximate-entry/oneband/params.json):
- **Hopping.** The full S.18 table, as the three-band ladder uses its full table: t = −0.482, t′ = 0.073, t″ = −0.102 eV, plus longer-range terms of up to 0.057 eV.
- **Interaction.** U and V₁ after the tail rule of `RESEARCH_OBJECTIVES.md`, as for the three-band U_d: U = 4.775 and V₁ = 0.881 eV (central fit; 4.764–4.791 and 0.871–0.897 eV across the fit variants), so U/|t| ≈ 9.9. The printed 4.995 and 1.109 eV still carry the uniform offset. Keep V to the nearest neighbour, the same truncation as the three-band ladder.
- **Variants.** U only first, to match the three-band onsite variant. U + V₁ uses [DGA2-H](../dga2h-hamiltonian-ledger/)'s static convention.
- **Operator content.** One-body part: unshifted S.18 hoppings with the normal-ordered interaction ([source audit](../../theories/approximate-entry/oneband-source/README.md), Check A). DGAmore carries only density–density U and V(q), so the audit's bond-charge term X and direct exchange K_ij cannot enter: the ladder solves the density-only truncation. The audit finds that this truncation misses the parent spin-wave velocity, and that no consistent truncation passes both parent gates. The one-band exchange scale is therefore uncalibrated: one-band outputs compare mechanisms, not magnitudes.

## What to do

1. **Validation at strong coupling.**
   - Determinant QMC at half filling is sign-free only with nearest-neighbour hopping ([kung2016](../../papers/kung2016/), p. 4). The controlled check therefore uses the t-only Hubbard model at U/|t| = 9.9 on a finite periodic lattice, with the ladder (its own DMFT included) on the same k-grid. This is a nearby Hamiltonian, not the La table. With the La t′ and t″, measure the half-filled sign before relying on it.
   - Published references first, needing no new code: Varney et al., PRB 80, 075116 (2009) (half-filled DQMC up to U = 16t at βt = 4–24), and Sengupta, Scalettar and Singh, PRB 66, 144420 (2002) (zone-boundary magnon dispersion). Then a matched run at βt ≈ 9.6 and 19.3 (580 and 290 K at |t| = 0.482 eV).
   - Determinant QMC: SmoQyDQMC.jl in the Julia environment that [DGA2-X](../dga2x-strong-coupling-references/) sets up (step 2), shared by both units.
   - Exact diagonalization of periodic clusters with [`cluster-ed`](../../solvers/cluster-ed/) (`ed3.hubbard`, `kron`). DGAmore needs rectangular k-grids, so use 2×2 and 4×2 tori; √8×√8 is not a grid. DGA2-X's caveats on tiny tori apply.
   - **Deliverable to [DGA2-M](../dga2m-parent-magnons/).** At half filling, the ratios r_m(q) = χ_m(q, iν_m)/χ_m(q, 0) for m = 1–3 along the magnetic zone boundary, (π, 0) to (π/2, π/2), ladder against DQMC on the same lattice; a 4 × 4 or larger lattice with L divisible by 4 holds both points. DGA2-M uses them to test whether the λ-corrected ladder carries a dispersive zone-boundary mode. It starts now, against the published QMC first, and is a kill test for the ladder's magnons.
   - **Not covered: ξ(T) for [TN1](../tn1-neel-from-ladder/).** At U/|t| = 9.9, J ≈ 4t²/U ≈ 0.19 eV, so T/J ≈ 0.26 at 580 K. The S = ½ Heisenberg ξ there is about 35 lattice spacings (renormalized-classical form, ρ_s = 0.18 J), and far larger at 290 K. Half-filled DQMC resolves ξ only where L ≫ ξ, roughly T/J ≳ 0.5 (above about 1,100 K) on feasible lattices.
2. **Matched physical questions** at DGA2-C's (T, p): λ_d(T) with the same channel ablations (magnetic-only against full), the antinodal Σ, χ_m(Q) and ξ. These doped runs come after step 1 and serve as a baseline only: they are not a scored row and not the test for renting a cloud node. Among them, the 580 K, p = 0.125 ablation goes first: it is cheap and answers the decision directly.
3. **Thermodynamic record** for [TH1](../th1-absolute-entropy/): at each point μ, n_G, the kinetic and potential energies (one- and two-particle), and χ_nn(q = 0, 0) beside dn_G/dμ. On the t-only validation model the same record at two temperatures and two densities gives the loop residual ∮[u dβ + βμ dn], which is the cheapest test of whether a ladder entropy means anything; published one-band entropies (Lenihan et al., PRL 126, 105701 (2021); Mikelsons et al., PRB 80, 140505 (2009)) are the references if it passes. The bare band is no shortcut to the specific-heat rows: its density-of-states maximum is at p = 0.60 with the full table ([check](../th1-absolute-entropy/checks/outputs/vanhove_log.txt)).
4. **Memory.** The arrays carry no 81× orbital factor, and the frequency box scales with βU/2π, with U = 4.775 eV instead of U_d = 8.956 eV. By DGA1's memory model ([query](../../lead/advice/2026-11-28-gpt6pro-ladder-query.md), §2) β = 160 at 96² needs about 33 GB with the shell at 800. That fits this 50 GiB machine only as the sole large job; otherwise it waits for [DGA2-P](../dga2p-distributed-ladder/).

## Gates before the run

- Validation thresholds as in [DGA2-X](../dga2x-strong-coupling-references/), with the reference's statistical error at most a third of each gate.
- Matched outputs carry DGA2-C's convergence gates.
- Expected measurement-model error: none. No measured row is compared.

## Step 1 registration

Ladder against determinant QMC on the same finite lattice, half-filled t-only Hubbard model. Machine-readable copy, read by the comparison script: [`gates.toml`](gates.toml). Written before any production run and not revised afterwards; a fixable numerical failure gets a new gate below this one, labelled as an amendment.

### Problem

- U/t = 9.9 (U = 4.772 eV at |t| = 0.482 eV; the La table's 4.775 eV gives 9.907), t′ = t″ = 0, n = 1, μ = U/2.
- βt = 9.64 and 19.28: β = 20 and 40 eV⁻¹, 580 and 290 K, the β of DGA1 and DGA2-M. J = 4t²/U = 0.404t, so T/J = 0.26 and 0.13.
- Lattices: 8 × 8 decides the check (it holds (π, 0), (3π/4, π/4) and (π/2, π/2)); 4 × 4 is run and gated as secondary. Larger lattices are not registered: the comparison is same-lattice, so size buys no accuracy here.
- Ladder: its own DMFT with the self-consistency summed on the same L × L grid, the local vertex of that DMFT, the `sp` λ-correction (magnetic channel only, as DGA1 and DGA2-M), Σ and χ on the same grid.
- DMFT branch rule: U/t = 9.9 lies near single-site DMFT's square-lattice Mott transition (Schäfer et al., PRB 91, 125109 (2015), Fig. 1, p. 2: coexistence around U ≈ 2.4–2.6 in units of 4t at T ≲ 0.02 × 4t), so βt = 19.28 may have two DMFT solutions. DMFT is started from both the U = 0 and the atomic-limit seed. If two solutions survive, the gate applies to the one warm-started from the βt = 9.64 solution (the cooling path); the other is run through the ladder and reported as a branch sensitivity.

### Published references (before any of our runs)

| | Paper | Number (locator) | Our run | Gate |
|---|---|---|---|---|
| R1 | Varney et al., PRB 80, 075116 (2009), arXiv:0903.2519 | Local moment C(0,0) = ⟨m²⟩ on 10 × 10 at βt = 12: 0.9053 at U = 8, 0.9521 at U = 12 (Fig. 4, p. 4; text p. 4: "By the time U = W = 8t, the local moment has attained 90% of its full value") | SmoQyDQMC, same lattice and β, C(0,0) = 1 − 2d, Δτ = 0.1 and 0.05, extrapolated in Δτ² | ±0.006 |
| R2 | Sengupta, Scalettar and Singh, PRB 66, 144420 (2002), arXiv:cond-mat/0205107 | Single-mode zone-boundary dispersion ω(π/2, π/2)/ω(0, π), ω = 2S(q)/χ(q, 0), 8 × 8, βt = 3: 0.887 at U = 6, 0.984 at U = 8 (Fig. 3, p. 3; text p. 3: "≈ −12%" at U = 6; "essentially flat within statistical error at U = 8.0") | SmoQyDQMC, same lattice and β, equal-time and integrated S^z correlations | ±0.015 |

- Points are read from the PDFs' vector paths by [`refs/extract_refs.py`](refs/extract_refs.py), so marker centres are exact (one reader; the paths leave nothing to a second reader's judgement). Varney's Δτ is not stated, so R1's tolerance allows an unknown Trotter offset of their run besides the statistics of both.
- Sengupta found U > 8 too noisy for their DQMC and shows the Heisenberg model (J = 0.4t, "U = 10") instead: no published QMC zone-boundary point exists at U/t = 9.9. R2 tests our S(q) and χ(q, 0) pipeline at U = 6 and 8; at U = 9.9 their trend is a reading, not a gate.
- Driver: [`refs/smoqy_hubbard.jl`](refs/smoqy_hubbard.jl) (SmoQyDQMC tutorial set-up, symmetric Trotter, exact kinetic exponential, adaptive stabilization interval); [`refs/run_refs.sh`](refs/run_refs.sh) runs both sets and applies the gates. A first attempt with a fixed stabilization interval of 10 slices was discarded on its numerical error alone (δG up to 1.3 at U = 12, Δτ = 0.1), before any value was read.
- **R1: fail.** C(0,0), Δτ² extrapolated, is 0.8927 ± 0.0007 at U = 8 (miss −0.0126) and 0.9443 ± 0.0008 at U = 12 (miss −0.0078), against a tolerance of ±0.006. Every run ended with δG ≤ 3 × 10⁻⁷.
  - Reading: the miss sits in the reference, not in our pipeline.
  - Our d = 0.0537(3) and 0.0278(4) agree within 1σ with the multi-method T = 0 benchmark of LeBlanc et al., PRX 5, 041041 (2015), Table III, p. 23. At U = 8 that benchmark gives AFQMC 0.0540(1), DMET 0.0540(1) and DMRG 0.0539(1); at U = 12 it gives 0.0278(1).
  - SmoQyDQMC's d also matches ED on the 2 × 2 torus at U/t = 9.9 to 10⁻⁴ (`code/HANDOFF.md`, check b).
  - Varney's Fig. 4 curve lies above the benchmark at every U, not only at the two gated points. At U = 2 and 4 it reads C = 0.640 and 0.766, against 1 − 2d = 0.615 and 0.748, so its d is 7–14% low throughout.
  - Nothing Varney states explains the offset:
    - They give no Δτ, Trotter form or stabilization setting, only the QUEST code with global moves and delayed updates (Sec. II, p. 2).
    - Their C(0,0) = ⟨(n↑ − n↓)²⟩ (Eq. 4, p. 4), with the particle–hole symmetric interaction at μ = 0, is the same quantity as ours.
    - The axis reading is exact to 0.0014: the frame edges sit at the 0.5 and 1.0 tick-label centres to within 0.4 pt, with 28 pt per 0.1.
    - Our un-extrapolated C moves away from theirs as Δτ grows (0.8905 at Δτ = 0.05, 0.8841 at 0.1, U = 8). A finite Δτ in our symmetric scheme therefore widens the gap. The sign in their scheme is not known.
  - R1 therefore excludes nothing about SmoQyDQMC, and Varney's Fig. 4 is no longer a reference here.
- **R2: protocol failed.** The difference alone is within tolerance: 0.890 ± 0.030 against 0.887 at U = 6, and 0.995 ± 0.052 against 0.984 at U = 8. But our statistical error is 6–10 times the allowed third of the gate (0.005), so the noise rule above makes R2 read "protocol failed". At U = 8 the ratio also moves by 0.04 between Δτ = 0.1 and 0.05.
  - Reading: R2 does not test our S(q) and χ(q, 0) pipeline at the required precision.
  - Reaching σ ≤ 0.005 needs 36–110 times these statistics, so it is not rerun. V1 tests the same post-processing against exact ED.
  - With R2 unresolved, no independent published check of the zone-boundary pipeline exists here. V1 at its funded statistics is the only validation of the post-processing.

### DQMC protocol

- SmoQyDQMC 2.0.14, Hirsch spin decomposition, local and reflection updates, symmetric Trotter, no checkerboard; δG ≤ 10⁻⁵ at the end of every walker (the stabilization interval is shortened until it holds: n_stab = 10 gave δG ≈ 10⁻⁵ at 8 × 8, βt = 19.28 in the timing pilot).
- Δτ = 0.1004, 0.0753, 0.0502 (L_τ = 96, 128, 192 at βt = 9.64; 192, 256, 384 at βt = 19.28). Every compared quantity Q is fitted to Q₀ + aΔτ² by weighted least squares; if the fit's p-value is below 0.01, Q(Δτ_min) is used with |Q₀ − Q(Δτ_min)| as a Trotter systematic.
- Measured: double occupancy; time-displaced Green function G(k, τ); time-displaced S^z correlation χ(q, τ). Matsubara transforms by quadrature on the τ grid (code in `code/`); Σ(k, iν_n) = iν_n − ε_k − G(k, iν_n)⁻¹ (Im part compared, so the Hartree convention drops out).
- Statistics: at least 6 independent walkers per (L, β, Δτ), each with ≥ 2,000 thermalization sweeps and ≥ 20 bins; jackknife over all bins after a binning plateau (errors at bin sizes b and 2b within 20%). Measurements continue until every gated quantity's reference error is at most a third of its gate, or the DQMC share of the budget (250 core-hours) is spent. Planned starting allocation: 20,000 measurements per walker on 8 × 8 and 10,000 on 4 × 4, half that at the two larger Δτ.
- Memory: a SmoQyDQMC Julia process holds about 1 GB resident, so bunny's 8 GiB allows at most six processes; more walkers run as threads of one process.

### Ladder protocol

- DMFT converged when Im Σ_imp(iν₀) changes by less than 0.002t over the last three iterations and G_imp matches the grid's G_loc within 0.5% at the ten lowest frequencies; n = 1 within 10⁻³.
- Vertex: at least 6 worm replicas for the jackknife. Box and shell are grown until each compared quantity changes by less than a third of its gate between the two largest settings. Ladder error σ_lad = √(σ_jack² + Δ_box² + Δ_shell²).
- Double occupancy from the one-particle (Galitskii–Migdal) form T Σ_{k,ν} Σ G / U; in the `sp` scheme the two-particle sum is fixed to DMFT's value, so it tests nothing. DMFT's d is reported beside it.

### ED-torus validations (2 × 2 and 4 × 2, U/t = 9.9, both β)

Tori fold the hopping by the lattice sum, so each bond along a length-2 direction is counted twice, as on the ladder's k-grid; DGA2-X's tiny-torus caveats apply.
- **V0, ED alone** (machine precision, 10⁻¹⁰): U = 0 limits against the analytic free-fermion χ₀ and G; ground energy against [`cluster-ed`](../../solvers/cluster-ed/)'s `kron.lowest` (independent code); χ_zz = χ_xx; χ(q, τ = 0) = S(q); χ(q = 0, iΩ_m≠0) = 0; discarded Boltzmann weight ≤ 10⁻¹⁰.
- **V1, the DQMC pipeline against ED** (driver, post-processing, jackknife and Δτ extrapolation together): the DQMC torus hopping matrix equals the ED one to 10⁻¹²; every G1–G4 quantity at the torus momenta agrees within 3σ_DQMC and within a third of its gate. No 8 × 8 or 4 × 4 DQMC number serves as a reference until V1 passes; a V1 failure is a pipeline bug, fixed and rerun, not a result.
  - **2 × 2, βt = 9.64: protocol failed.** 6.5 core-hours; 1,176 blocks per Δτ run; DQMC protocol, walker test and plateau ok.
    - 13 of the 14 gated elements pass. No element shows a pipeline bias: the largest |d| is 2.63σ, against the fail bound z = 3.17.
    - The failing element is χ_m(π, π, iΩ₃) = 0.3480 ± 0.0022 against ED's 0.3422. That is 1.7% off, at 2.6σ, just past a third of the gate (1.67%). V1's pass needs |d| ≤ gate/3.
    - G2's E₃ at (π, 0) agrees to 0.4% ± 0.4%, G3 to 0.2%, and Im Σ to 0.2%.
  - **4 × 2, βt = 9.64: protocol failed.** 6.0 core-hours; DQMC protocol, walker test and plateau ok.
    - 18 of 25 gated elements pass, and none exceeds the fail bound z = 3.35.
    - Four independent values sit past a third of their gate:
      - χ_m(π, π, 0): −1.8%, 2.9σ;
      - χ_m(π, 0) at m = 0 and 1: −1.7% and −2.0%, 1.1–1.4σ, the smallest χ, whose error is itself about a third of the gate;
      - Im Σ(0, π, iν₀): −2.1%, 3.0σ (G4 and S1 read the same value).
    - G3 agrees to 0.14% (2.5σ), and G2's E₃ to 0.4%.
    - Over both tori, several elements sit at 2.5–3σ, and G1's χ² over 4 × 2 is 26 for 16 elements.
    - Per-Δτ values against ED point to the Δτ extrapolation:

      | Quantity | Δτ = 0.100 | 0.075 | 0.050 | Extrapolated |
      |---|---|---|---|---|
      | d | +14.6% | +8.3% | +3.8% | +0.14% |
      | χ_m(π, π, 0) | −9.1% | −6.9% | −3.2% | −1.8% |
      | χ_m(π, 0, iΩ₁) | −7.2% | −7.5% | −2.0% | −2.0% |
      | χ_m(0, π, iΩ₁) | −5.9% | −2.8% | −1.0% | +0.7% |

      - d is quadratic in Δτ (14.5–14.9% per 0.01 Δτ²), and its extrapolation lands on ED.
      - The time-displaced χ_m(iΩ_m) is not quadratic over Δτ = 0.05–0.10, so the Δτ² fit leaves 1–2% residuals, the size of a third of G1's gate.
      - The registered 8 × 8 set (L_τ = 96, 128, 192 at βt = 9.64) spans the same Δτ range.
  - **2 × 2, βt = 19.28, spin (z) field: protocol failed.** This is A9's exact-torus record, read under its own registration (L_τ = 192, 256, 384) with A13's V1 family of five (fail bound z = 3.31). 6.6 core-hours; DQMC protocol, walker test and plateau ok.
    - G1 (8 elements), G3, G4, S1 and S2 pass. The largest |d| is 1.68σ.
    - The protocol failure is G2's gated E₃ at (π, 0): +0.053 ± 0.051 (2.3%) against ED's 2.30. The error itself exceeds a third of the gate.
    - Reading: on the exact torus the spin field shows no bias at βt = 19.28. A9's start dependence is a large-lattice effect.
    - The rotation-invariant estimator cannot be measured here: the run did not measure χ_xx.
- **V2, the ladder against ED** on the same tori, G1–G4 tolerances: reported as the tiny-torus ladder bias, outside the check (on a 4-site Hubbard ring at U = 2t the λ-corrected ladder already gave a non-causal Σ, Valli et al., PRB 91, 115115 (2015), Fig. 14).

### Gates

Pass if |ladder − DQMC| ≤ tolerance, at both temperatures, on 8 × 8; otherwise a miss, recorded per quantity as the measured ladder bias with its combined error. Noise rule: if the DQMC error or the ladder error exceeds a third of a gate, that comparison reads "protocol failed".

| | Quantity | Where | Tolerance | Error allowed (each method) |
|---|---|---|---|---|
| G1 | χ_m(q, iΩ_m), m = 0–3 | (π, π), (3π/4, 3π/4), (π, π/2), (π, 0), (3π/4, π/4), (π/2, π/2) | ±5% | 1.7% |
| G2 | E_m = Ω_m √(r_m/(1 − r_m)), r_m = χ_m(q, iΩ_m)/χ_m(q, 0), m = 1–3 | (π, 0), (3π/4, π/4), (π/2, π/2) | ±3% | 1% |
| G3 | double occupancy | | ±2% | 0.7% |
| G4 | Im Σ(k, iν₀) | (π, 0), (3π/4, π/4), (π/2, π/2) | ±10 meV = ±0.0207t | 0.0069t |

- G2 gates the m with the smallest propagated DQMC error at each (β, q), chosen from DQMC data alone; the other m are reported. σ_E/E = (σ_r/r)/(2(1 − r)), so for a single pole at 0.95t (2Z_cJ) r₁ = 0.68, r₂ = 0.35, r₃ = 0.19 at βt = 9.64 and r₁ = 0.90, r₂ = 0.68, r₃ = 0.49 at βt = 19.28, and ±3% in E is ±1.9% in r₁ at 580 K and ±0.6% at 290 K.
- 4 × 4: same gates at (π, π), (π, π/2), (π, 0), (π/2, π/2), reported as secondary.
- Supplementary, same noise rule, not deciding the check: S1, Im Σ(k, iν₀) within ±5% relative; S2, R(k) = G(k, β/2)/G⁰(k, β/2) within ±0.03 and the same verdict under DGA2-M's precondition (a) (gapped ≤ 0.10, metallic ≥ 0.30).
- Amendment, registered before any run: if G4 reads "protocol failed" because the DQMC Σ error exceeds a third of its gate, S1 is the self-energy comparison whose bias enters DGA2-M's u_method. G4's own verdict is still recorded as it reads.
- Physical-failure flags of the ladder, each a result: F1 non-causal (Im Σ(k, iν_n) > 3σ for any k and n ≥ 0; χ_m ≤ 0; r_m outside (0, 1) or not decreasing in m); F2 no `sp` root with χ^λ(q, 0) > 0 on the whole grid; F3 flat: the spread std_q(ln E_m) over G1's list without (π, π) is below a third of DQMC's while DQMC's exceeds 3σ.

### Expected errors and outcome

| Source | Expected size | Handling |
|---|---|---|
| DQMC statistics | ≤ 1% on χ_m, ≤ 0.5% on r_m, ≤ 0.1% on d | walkers until gate/3 |
| Trotter at Δτ = 0.05 | ≤ 1% on χ_m(iΩ_m ≥ 1) | Δτ² extrapolation |
| τ → iΩ quadrature | ≤ 0.1% | Δτ extrapolation absorbs it |
| DQMC Im Σ(k, iν₀) | 0.01–0.1t: G(k, iν₀) is small in the insulator and \|Σ\| reaches tens of t, so 10⁻³ relative noise on G is ≥ 0.01t on Σ | G4 likely reads "protocol failed"; S1 then carries the Σ comparison |
| Ladder vertex statistics | 1–3% on χ_m at βU = 95–191 | replicas |
| Ladder box and shell | DGA1 saw 5–6% on χ_m (three-band) | grow until below gate/3; if memory or time stops it, "protocol failed" |
| Measurement model | none | no measured row |

- Expected outcome, written now: a miss on G2 at the zone boundary, with the ladder's E_m below DQMC's. In the strong-coupling limit the ladder's static χ is the mean-field Heisenberg form 2/(2T − I_q) and its dynamic part is nearly flat in q (Krien, PRB 99, 235106 (2019), Eq. 21 and Fig. 7); at the zone boundary I_q = 0, so χ(q, 0) stays Curie-like at T/J = 0.13–0.26, far above the exact value, which pushes r_m and E_m down.
- **What each outcome means for [DGA2-M](../dga2m-parent-magnons/):**
  - Pass at both β: the one-band ladder bias at the zone boundary is below 3% in E_m (about 9 meV on a 300 meV magnon) and becomes DGA2-M's u_method, labelled "DGA2-1B one-band, same-lattice DQMC". Transfer to the three-band ladder is an assumption: its DMFT parent is metallic, while this one may be insulating.
  - Miss: the measured bias δE/E per q and β is DGA2-M's u_method. If it exceeds 4.7% (14 meV of 300 meV, t09's allowance), the ladder cannot carry t09 and JV1's strong-coupling route carries the row.
  - A flag F1–F3 is a method limit at U/t = 9.9: DGA2-M records it and the strong-coupling route carries t09.
  - Protocol failed: no conclusion; re-register a fixed protocol and continue.

### Budget

500 core-hours on bunny, counting running jobs: about 250 for DQMC (timing pilot: about 0.4 s per sweep with time-displaced measurements at 8 × 8, L_τ = 384, one core), the remainder for DMFT and vertices (DGA1's 580 K vertex took about 25 core-hours at βU_d ≈ 180) and ED (minutes).

- **Production funding rule** (with A13 not admitted, only βt = 9.64 is projected, 8 × 8 and 4 × 4):
  - Production starts in the registered order if the projection fits under both the 500 core-hour unit ceiling and the 250 core-hour DQMC stop. If it does not, a reduced plan goes to the lead before either cap is passed.
  - The gates that decide the step-1 check are funded first.
  - A gate element out of reach is registered as "protocol failed (underpowered)" before production, never dropped.
  - **Projection (8 × 8, βt = 9.64)**, from the chunk's L_τ = 192 run (6 walkers × 10,000 measurements, 3.71 core-hours on bunny), with `checks/fund_plan.py`:
    - Inputs: production factor F = 6.33 (A15's 10k/10k/20k at L_τ 192/256/384), error scale S = 0.98 (the Δτ² extrapolation at that allocation).
    - The starting allocation costs 23.5 core-hours, the chunk's L_τ = 192 run included.
    - Multipliers that bring each element to the equal-share target gate/(3√2):
      - G3 0.16;
      - G1 off (π, π): 1.4–5.8, the largest at (π, 0);
      - G1 at (π, π), m = 0: 5.5;
      - G2's gated E₃: 2.6 at (3π/4, π/4), 4.3 at (π/2, π/2), 9.9 at (π, 0);
      - S1: 0.4–9.5.
    - **Out of reach, registered as "protocol failed (underpowered)" before production (`[dqmc.A18]`):**
      - G1 χ_m(π, π, iΩ_m) at m = 1, 2, 3: × 46, 124 and 119, that is 1,100–2,900 core-hours;
      - G4 at every k, whose quadrature error alone exceeds its target, besides × 4,000 in statistics.
    - **Every other deciding element** reaches its target at × 9.9, which is 233 core-hours for this file. The 4 × 4 starting allocation is about 0.6 core-hours; its multipliers are measured on that allocation before extension.
    - **Spending so far:**
      - DQMC so far (chunk, V1 with A15's rerun, A9, A13, R1, R2, timing): about 58 core-hours.
      - Other: the DMFT study and polish about 23; ladder production at both β about 35.
    - **The full plan therefore totals about 350 core-hours for the unit, under the 500 ceiling.** DQMC totals about 295 if the 250 stop counts all DQMC, and about 240 if it counts production only.
    - At × 8.0 (the 250 stop counting all DQMC), every deciding element except G2 at (π, 0) and S1 at (π, 0) reaches the equal-share target. Those two reach 0.79 × gate/3. They then pass the noise rule if the ladder's error is at most 0.61 × gate/3.
  - **Plan, with a budget reallocation before any production data:**
    - The DQMC share is 320 core-hours. It counts all DQMC compute of the unit on both machines, and the remainder (DMFT, vertices, ED) keeps 180 of the 500. The unit ceiling stays at 500.
    - Gates, the equal-share target and A18's list are unchanged.
    - Why: G2 at (π, 0) is the core of the step-1 question. At × 8 it would rest on the ladder's error under the noise rule, for a saving of about 45 core-hours.
    - Order: 8 × 8 at βt = 9.64 toward × 10 of the starting allocation, then 4 × 4 under the same rule, all inside the 320.
    - Stopping rule: measurements stop when every funded element (every gate element outside A18) reaches its equal-share target, or when the 320 is spent, whichever comes first. If the 320 runs out first, the elements are read under A5's noise rule as registered, with no further extension.
    - Stages:
      - Stage 1 runs × 3 of the starting allocation on every Δτ run: 30k, 30k and 60k measurements per walker at L_τ 192, 256 and 384.
      - Each later stage sets the measurements to the need projected from the current extrapolated file, at most × 10 in total, within the 320 (`checks/fund_plan.py` with F = S = 1).
    - Guard: the decision to stop or extend uses only the reference errors σ against each element's target. Between stages, no gate verdict and no ladder–DQMC difference is computed or looked at. The gates are read once, on the final data.

### Amendments before production

Registered before any production run, after the code checks in [`code/HANDOFF.md`](code/HANDOFF.md) showed four registered tests failing for reasons of statistics or noise rather than physics. Machine-readable in `gates.toml` (its "Amendments" block and the keys marked there). The low-statistics 8 × 8 ladder and DQMC numbers of the code checks are not results, and nothing uses them.

- **A1, self-energy.**
  - G4 stays as registered. It is expected to read "protocol failed", because the DQMC Σ noise is far above 0.0069t. S1 then carries the Σ comparison for DGA2-M, as the earlier amendment says.
  - V1's Im Σ element takes S1's relative tolerance at a third (1.67%) instead of 0.0069t absolute.
- **A2, V1 statistics.**
  - Check (b) passed within 3σ but read "fail" on E₃ (2.3% off, 1.4% error) for lack of statistics. V1 for G2 is therefore funded at about ten times check (b)'s statistics, 15–30 core-hours, with ≥ 1,000 blocks per Δτ run.
  - Order of the runs:
    1. 2 × 2 at βt = 9.64, the setting of check (b);
    2. 4 × 2 at βt = 9.64, the rectangular torus;
    3. 2 × 2 at βt = 19.28, the low temperature.
  - The order and the measured costs are recorded with the runs.
- **A3, binning plateau** (replaces "errors at b and 2b within 20%").
  - The test is one-sided: g = √(2N₂/N) · err(2b)/err(b) − 1 per element, with N blocks and N₂ merged pairs. The factor removes the bias from each walker's unpaired last block. Only error growth signals blocks that are still correlated.
  - Threshold: the exact distribution of g for uncorrelated Gaussian blocks gives the threshold at a family-wise false-alarm rate of 5% (Šidák). The family is every element a comparison reads, once per Δτ run, taken at the smallest paired block count 2N₂ among the runs.
  - Each Δτ run needs at least 1,000 blocks. At about 400 blocks the measured rate is 0.051 for Gaussian blocks and 0.057 for heavy-tailed ones (0.058 and 0.066 before the exact law of A10); at about 1,200 it is 0.049–0.053.
  - An element above the threshold reads "protocol failed". Code: [`code/plateau_threshold.py`](code/plateau_threshold.py). Measured false-alarm rates are in the table below.
- **A4, DMFT convergence** (replaces 0.002t on Im Σ_imp(iν₀) and 0.5% on G_imp against G_loc).
  - Why it changed: at U/t = 9.9, Im Σ_imp(iν₀) is −24t to −60t, and the CT-HYB noise between iterations is several t. Criteria tied to that noise:
  - **D1, stationarity.** The least-squares slope of Im Σ_imp(iν₀) over the last six DMFT iterations is zero at p ≥ 0.01.
  - **D2, precision of the ladder input.** The replica standard error of Im Σ_imp(iν₀) from the 1p worm stage, the Σ that enters DGAmore, is ≤ 1%.
    - The basis is S1's allowed error of 1.67% (5%/3). The DMFT Σ enters the ladder Σ additively, so 1% leaves 1.3% in quadrature for the vertex part.
  - **D3, self-consistency at the ladder input.** |Im[G_imp − G_loc[Σ_imp]]| ≤ 3σ (replica jackknife) at the ten lowest frequencies, with G_loc summed on the L × L grid.
    - This is the test the code checks missed: at βt = 19.28 the Legendre loop and the worm stage disagreed by 25%.
  - **D4.** n_imp = 1 within 10⁻³.
  - The self-energy estimator of the DMFT loop is a numerical setting, chosen in the seed study so that D1–D4 pass: Legendre with Dyson, or the worm symmetric improved estimator that the replicas use.
  - **Branch rule, extended.**
    - Two solutions means that both seeds pass D1–D4 and differ by more than 3σ in Im Σ_imp(iν₀) or d at the ladder input.
    - If that happens at βt = 9.64, the cooling path there starts from βt = 4.82, where both seeds are run to show a single solution; if 4.82 also has two, it starts from 2.41.
    - βt = 19.28 warm-starts from the gated 9.64 solution, as registered.
- **A5, three-way reading** (replaces the per-method noise rule for G1–G4, S1 and S2, and covers χ_m at m ≥ 1). With d the deviation and σ = √(σ_ref² + σ_ladder²), each the element's total 1σ error, so that ±2σ is the 95% band:
  - pass: |d| + 2σ ≤ gate and σ ≤ gate/3;
  - miss: |d| − 2σ > gate, a resolved miss whatever σ is;
  - otherwise "protocol failed".

  V1 keeps its two registered conditions as its pass. It fails, as a pipeline bias, only if |d| > 3σ or |d| − 2σ > gate/3; otherwise it reads "protocol failed".
- **A6, walker consistency.**
  - For each element and Δτ run, a one-way analysis of variance of the W walker estimates: an F test with the per-block variance pooled over the walkers, against F(W − 1, Σ_w(n_w − 1)), with n_w blocks per walker. Pooling removes the error-on-error of single walkers: a χ² with each walker's own error fired in 6–8% of synthetic files.
  - The DQMC file fails if any p-value is below 0.05 divided by the family size (Bonferroni, the same family as A3). Every element of the comparison then reads "protocol failed".
  - This test answers the reflection acceptance of about 10⁻⁴ and the walker spread of 1.9 seen in check (b).
- **A7, F1 with errors.** χ_m + 3σ ≤ 0; r_m + 3σ ≤ 0 or r_m − 3σ ≥ 1; r_{m+1} − r_m ≥ 3√(σ_m² + σ_{m+1}²), with r₀ = 1. Im Σ stays at 3σ. The 3σ is replaced by A10.

A8–A11 follow an independent review of the code and of A1–A7, before any production run.

- **A8, DMFT input noise in the ladder error.**
  - Before: every replica's 1p and 2p stages started from the last iteration of the one DMFT loop, so all replicas shared its hybridization and its noise. D3 then set a difference driven by that single iteration against the replica spread, and would fail for a converged loop; the shared noise was also missing from the ladder error.
  - Now each replica first runs one DMFT iteration of its own from the converged loop (worm estimator, mixing 0, its own seed, at least as many measurements as its 1p stage). Its 1p and 2p stages start from that iteration, so part of the DMFT input noise enters the replica jackknife, D3 and the ladder error.
  - The part left out: the final iterations all start from the same loop, whose own noise ε passes into every replica as about J²ε, with J the contraction of the DMFT map (estimated 0.3–0.7). A12 measures it.
  - Production ladder runs take the converged loop of the DMFT study as their starting file instead of repeating the loop.
  - The DMFT study started before A8, so its replicas share the loop's last iteration. The study is read as follows; D1–D4 proper are read on each production ladder file.
    - D1, D2 and D4 are read as registered. D2 there is a lower bound, because the shared noise is missing.
    - D3 of the study is recorded but not read.
    - The branch rule's σ for each seed is √(SE_rep² + s_iter²). SE_rep is the replica standard error. s_iter is the standard deviation of the same quantity (Im Σ_imp(iν₀), or d) over the loop's last six iterations, an upper bound on the shared noise.
    - With one solution at βt = 9.64, the gated loop is the U = 0 seed's and the atomic seed's loop is its A12 partner.
    - At βt = 19.28 the study runs four loops: the cooling loop from the gated 9.64 loop with its 1p replicas (D1, D2 and D4 read), and, without replicas, a second cooling loop from the partner (A12), the U = 0 seed and the atomic seed.
    - A loop without replicas is read from its last iteration with σ = s_iter, on D1 and on D4 at that iteration; D2 does not apply. Its role is a branch or loop partner. A branch that the ladder must run then gets the full D1–D4 on its own ladder file.
- **A9, DQMC ergodicity.**
  - Why: the reflection update is accepted at about 10⁻⁴ per sweep on 2 × 2, and less on larger lattices at lower temperature. A Néel vector pinned along z would bias χ_zz. Every walker would share that bias, and the walker test cannot see a shared bias. The transverse estimator is heavy-tailed at finite τ in the Ising field, so only its equal-time value can serve as a check.
  - Before production at βt = 19.28, one 8 × 8 run at L_τ = 192 with the transverse estimator on. Four walkers, two from random fields and two from a z-polarized Néel field (`dqmc_run.jl --start neel`), each with 2,000 thermalization sweeps and 10,000 measurements (about 3 core-hours; `dqmc_post.py ergodicity`).
  - **E1:** equal-time S_xx(q) − S_zz(q). **E2:** random-start mean minus Néel-start mean of S_zz(q) and χ_m(q, 0).
  - Both are read at (π, π) and G2's momenta against 5% of the value (G1's tolerance). An element passes if |d| + 2σ ≤ limit and σ ≤ limit/3, and fails if |d| − zσ > limit, with z the two-sided normal quantile at a Šidák level of 5% over the 12 elements (2.86); otherwise it is inconclusive.
  - The run is read only if every walker completed the registered thermalization and measurements (counted from the bins read), at least two walkers started from each start, every walker can enter the walker test, and S_zz, S_xx, their difference and χ_m(q, 0) pass the A3 plateau test. Otherwise it reads inconclusive. The plateau test runs within walkers (each walker's blocks shifted to the pooled mean), so a start offset is read by E2 and the walker test and does not pass for autocorrelation. The A6 walker test on the same elements, across all four walkers, reads fail if it fails.
  - These validity rules and the Šidák fail bound were added after the second review. That reviewer had seen a partial read of the running A9 run (7 blocks, incomplete walkers), which the rules now exclude; no other A9 value was read before they were fixed.
  - What each outcome means:
    - pass: production as registered;
    - fail: production at βt = 19.28 stops and goes to the lead, because the z-field estimator is biased at this size and temperature;
    - inconclusive: production goes ahead, and its own walker split carries the test.
  - Production walkers alternate random and Néel starts at both β, so the walker test (A6) sees any dependence on the start.
  - **Outcome: inconclusive.** 4 walkers of 10,000 measurements each; 5.6 core-hours on WSL (`dga21b-a9`). The run is not usable under the validity rules: the within-walker plateau test fails (g = 0.39 against 0.066). The walker test fails as well (smallest p = 8 × 10⁻²⁰ against 3 × 10⁻³).
  - Reading: the z-field estimator does not sample the direction of the Néel vector within a run at this size and temperature.
    - At (π, π), random-start walkers give χ_m(q, 0) = 105 ± 5 and S_zz = 3.24 ± 0.14. Néel-start walkers give 134 ± 5 and 3.86 ± 0.14. That is 24% and 17% apart; the errors are from blocks that have not plateaued, so they are lower bounds.
    - At G2's zone-boundary momenta, random-start S_zz lies 4% above Néel-start S_zz at all three points (1.2–2σ each, same sign), as the sum rule requires when the (π, π) peak loses weight. That is close to G1's 5% tolerance.
    - E1 cannot be read: the transverse estimator's error at (π, π) is 7.8, against S_zz = 3.6.
    - So a βt = 19.28 production reference with this estimator would most likely fail the A6 walker test at every element and read protocol failed. By the registered consequence production goes ahead, but the 19.28 DQMC production goes to the lead first.
- **A10, multiplicity.**
  - **D3:** the bound is the two-sided Student t quantile with (replicas − 1) degrees of freedom, at a Šidák level of 5% over the ten frequencies (4.75 at six replicas). A six-replica jackknife has t₅ tails, so a 3σ bound fires in about a quarter of converged runs.
  - **F1:** the one-sided Student t quantile with (replicas − 1) degrees of freedom, at a Šidák level of 5% over every test F1 makes at the irreducible momenta, replaces 3σ. At six replicas and 1,300–2,600 tests on 8 × 8 (set by the number of fermionic frequencies) this is 12–14σ: F1 then catches only gross non-causality, and smaller violations show up in D1–D4 or not at all.
  - **V1 fail:** V1 fails when |d| > z σ_DQMC, where z is the two-sided normal quantile at a Šidák level of 5% over the gated elements of a comparison times the three V1 comparisons (z = 3.17 on 2 × 2). V1's pass is unchanged.
  - **A3's threshold** takes the exact law for N blocks and N₂ pairs: (1 + g)² = (N − 1)/(N₂ − 1) · Beta((N₂ − 1)/2, (N − N₂)/2).
- **A11, outcome precedence and the ladder protocol.**
  - **Precedence**, checked in this order:
    1. The ladder protocol fails → protocol failed.
    2. F1 or F2 raised → miss; these flags need no reference.
    3. The DQMC protocol or walker test fails → protocol failed. Before this, a miss against a failed reference counted.
    4. Any gated miss, or F3 → miss.
    5. Any element that reads protocol failed → protocol failed.
    6. Otherwise → pass.

    A flag on a ladder whose DMFT input failed D1–D4 is not read as a result of the method.
  - **F3** is evaluated only when the DQMC protocol and the walker test pass and e_spread passes the plateau test. e_spread joins the A3 and A6 family.
  - **Ladder protocol**, read from the ladder file:
    - D1–D4;
    - at least six replicas;
    - A8 in force;
    - errors from `obsfile.py combine` with a box, a shell and a loop partner (A12);
    - each replica's 1p and 2p stages started from its own final iteration (A8);
    - at βt = 19.28, a DMFT loop warm-started from 9.64, with the record kept through a copied loop file.
  - **G2** is read through r. Each file's r ± 2σ is mapped through E(r), with r clipped to [0, 1), and the one-sided half-widths are added in quadrature. Before, r ≤ 0 gave no E and read as a miss, and r slightly above 0 gave a diverging linearized σ_E. r near 0 at the zone boundary for m ≥ 1 is expected at this coupling.
    - E is 0 for r ≤ 0 and infinite for r ≥ 1. When either central E is infinite, the band is the plain interval of differences between the two files' mapped ranges.
    - The reference must give a finite, positive E (r_ref > 0, which sets a positive limit) with a finite error and r_ref + 2σ > 0, else the element reads protocol failed; a test value that is not a number reads miss.
  - The walker test reports the elements it cannot test, where an error is not finite or is zero in a walker.

- **A12, DMFT loop noise in the ladder error.** Every production ladder file has a loop partner: the same ladder run on an independent converged DMFT loop on the same branch. At βt = 9.64 the partner is the other seed's loop; at 19.28 it is a second cooling loop started from the other 9.64 seed. `obsfile.py combine --loop` adds δ_loop, the change of each output between the two, in quadrature to the jackknife, δ_box and δ_shell. It covers the J²ε left out by A8.
  - `combine` records each partner's DMFT loop, start and box. The ladder protocol requires the box and shell partners to differ from the main run in their box or shell only, on the same loop file, and the loop partner to use a different loop with the same start in β and the same settings.
  - Beyond a smaller partner box, F1 tests Im Σ against the jackknife error alone.
- A ladder or DQMC value that is not finite reads as a miss on the test side, protocol failed on the reference side, and raises F1 when it is χ_m, Σ or r.

False-alarm rates of A3 (with A10's exact law) and A6 were measured through `dqmc_post.py`'s own rebin and jackknife on synthetic uncorrelated blocks: 4,000 files per row, binomial error 0.003, six walkers; `plateau_threshold.py`. "t6" means heavy-tailed blocks (Student t, 6 degrees of freedom). Forty elements is one 8 × 8 Δτ run; 120 is the three-run family.

| Blocks per walker | Blocks | Elements | Blocks distributed as | Plateau threshold | Plateau rate | Walker rate |
|---|---|---|---|---|---|---|
| 67 | 402 | 40 | Gaussian | 0.102 | 0.051 | 0.043 |
| 67 | 402 | 40 | t6 | 0.102 | 0.057 | 0.046 |
| 196 | 1,176 | 40 | Gaussian | 0.060 | 0.050 | 0.049 |
| 196 | 1,176 | 40 | t6 | 0.060 | 0.052 | 0.050 |
| 196 | 1,176 | 120 | Gaussian | 0.066 | 0.053 | 0.045 |
| 196 | 1,176 | 120 | t6 | 0.066 | 0.049 | 0.050 |
| 400 | 2,400 | 120 | Gaussian | 0.047 | 0.053 | 0.050 |
| 400 | 2,400 | 120 | t6 | 0.047 | 0.052 | 0.044 |

- At ≥ 1,000 blocks the plateau rate averages 0.0515 ± 0.0014 over the six rows, consistent with 5%. The walker rate is ≤ 0.050.
- Correlated elements lower both rates.
- The first version of each test failed this measurement and was replaced before registration. The two-sided growth without the unpaired-block factor fired in 0.135 of files at 402 blocks. The χ² with each walker's own error fired in 0.06–0.08.
- Re-reducing check (b)'s 2 × 2 data with the amended code reads: G1, G3 and G4 pass; G2 "protocol failed" (E₃ 2.3% off with a 1.4% error); walker test ok (smallest p 0.017 against a cut of 1.2 × 10⁻³); plateau ok. V1 at the funded statistics replaces it.

### DMFT study (8 × 8)

- **βt = 9.64: one solution.** Both seeds pass D1, D2 and D4 (`code/checks/dmft_study.py`):

  | Seed | D1 p | D2 | D4 n_imp | Im Σ_imp(iν₀) | d |
  |---|---|---|---|---|---|
  | U = 0 | 0.12 | 0.0046 | 1.00029 | −26.12 ± 0.49 | 0.02453 ± 0.00022 |
  | atomic | 0.91 | 0.0026 | 0.99963 | −27.50 ± 0.50 | 0.02399 ± 0.00007 |

  - The seeds differ by z = 1.97 in Im Σ_imp(iν₀) and 2.31 in d, below the 3σ of the branch rule (σ = √(SE_rep² + s_iter²)).
  - The gated loop is the U = 0 seed's; the atomic seed's loop is its A12 partner.
  - The two loops differ by 5% in Im Σ_imp(iν₀), about twice what the per-iteration scatter of each loop (s_iter ≈ 1.8%) gives. A difference of this kind is what δ_loop carries into the ladder error; at 5% it alone would exceed the S1 bound of 1.67%.
  - Cost: 3.75 core-hours for both runs.
  - The branch rule's s_iter term hides a resolved gap: by the replica errors alone the seeds differ by 1.38 ± 0.14 (10σ). Over their last six iterations the loops sit at −26.17 (U = 0 seed, approaching from above) and −27.73 (atomic seed, from below).
- **9.64 loop extension**, registered before it runs:
  - Why: either the loops have not converged (slow approach near the Mott crossover), or they settle at different points. A12 would carry a 5% loop difference into the ladder error, so G4 and S1 would read protocol failed and G1 might too.
  - What: each loop continues from its own last iteration for 15 iterations, with mixing 0.5 and 6 × 10⁶ measurements per rank, and no replicas.
  - Read: the last-six means of Im Σ_imp(iν₀) of the two extended loops, with σ from each loop's last-six scatter divided by √6.
    - If they agree within 2σ, the extended loops become the 9.64 production inputs (gated: U = 0 seed; partner: atomic seed).
    - Otherwise the gap is a property of the DMFT map at this temperature. The original loops are used, A12 carries the gap into the error, and the expected noise-rule failures are reported to the lead before ladder production.
- **9.64 loop extension: fail** (registered rule: agree within 2σ). Last-six means −26.80 ± 0.12 (U = 0 seed) and −27.21 ± 0.06 (atomic seed): a gap of 0.42, z = 3.02. D1 passes for both (p = 0.37 and 0.42), and n_imp = 1.0002 and 0.99997. Cost 2.4 core-hours.
  - Reading: one fixed point, approached slowly from both sides. The gap closed from 1.56 to 0.42 over 15 iterations, about 0.91 per iteration at mixing 0.5, so the DMFT map's contraction is J ≈ 0.8 near the Mott crossover.
  - With that contraction, successive iterations are correlated at about 0.9. The registered σ (scatter/√6) then understates the error of a six-iteration mean about threefold, so the remaining 1.5% gap is within the loops' own noise.
  - The same J amplifies the loop's stationary noise to about 1.2% of Im Σ_imp(iν₀). A δ_loop of 1–2% on Σ is therefore expected in the ladder error, at S1's bound of 1.67%.
  - Next decision: the registered consequence of a fail keeps the original 20-iteration loops, which are worse converged (gap 1.56). Which loops feed production at 9.64 goes to the lead before ladder production.
- **βt = 19.28: one solution, the insulating one.**
  - coolA, the cooling loop from the gated 9.64 loop, passes D1 (p = 0.82), D2 (0.71%) and D4 (1.00015). Im Σ_imp(iν₀) = −49.5 ± 0.35 at the 1p stage.
  - Against coolA, the branch rule reads z = 0.41 for the U = 0 seed, 2.41 for the atomic seed and 0.97 for coolB (the second cooling loop, from the atomic 9.64 loop). All loops pass D1 and D4.
  - Last-six means: coolA −50.6, coolB −50.9, U = 0 seed −50.1, atomic seed −53.3, the last still approaching from below.
  - The U = 0 seed starts at −1.6 and joins the insulating solution within 12 iterations: no metallic solution survives at this U and βt.
  - One iteration scatters by 3–5% in Im Σ_imp(iν₀) at 4 × 10⁶ measurements per rank, twice the relative scatter at 9.64. The last iterations of coolA and coolB, the production input and its A12 partner, differ by 3.4%.
- Study cost: 11.2 core-hours on bunny (`dga21b-dmft`).

### Amendments after the A9, DMFT-study and V1 readings

Registered before the runs they govern; machine-readable in `gates.toml` ([dqmc.A13], [dqmc.A15], [ed.A13], [ladder.A14], [flags.A16]). No outcome already read is revised.

- **A13, βt = 19.28 references from the density-channel field.**
  - Why: A9's reading. The spin (z) field does not sample the direction of the Néel vector at 8 × 8, βt = 19.28.
  - What changes: `dqmc_run.jl --hst density` uses SmoQyDQMC's `HubbardDensityHirschHST`.
    - The field couples to n↑ + n↓ with an imaginary coupling, so both spins share one complex Green function.
    - Every configuration is spin-rotation invariant: χ_xx = χ_yy = χ_zz configuration by configuration, so the rotation-invariant estimator (χ_xx + χ_yy + χ_zz)/3 is χ_zz.
    - At half filling on this bipartite lattice the weight is real and non-negative.
  - If admitted, every βt = 19.28 DQMC reference (8 × 8, 4 × 4, and the 2 × 2 V1) uses the density field. Its walkers alternate random and uniform starts: s = +1 everywhere, the field's ordered extreme, since it has no Néel pattern.
  - βt = 9.64 keeps the spin field; its production walker split (A9) carries the start test there.
  - **Admission test**, density field, U/t = 9.9, βt = 19.28, before any βt = 19.28 production:
    - **T0, machine level on every bin read:** |sign − 1| ≤ 10⁻⁸; |S_xx − S_zz| ≤ 10⁻¹⁰ on runs with `--spinx 1` (T1's 4 × 4 runs).
    - **T1, start dependence:** A9's reading and validity rules (`dqmc_post.py ergodicity`), on E2 only, because E1 vanishes by T0.
      - Lattices: 4 × 4 at L_τ = 768 (A15's smallest Δτ) and 8 × 8 at L_τ = 192 (A9's setting, for a direct comparison with the spin field).
      - Each lattice: two random and two uniform walkers, 2,000 thermalization sweeps and 10,000 measurements each.
      - Elements: S_zz and χ_m(q, 0) at (π, π) and G2's momenta, with Šidák z over each lattice's elements.
      - A lattice that reads inconclusive is extended once, by 10,000 measurements per walker, and read again.
    - **T2, V1 at βt = 19.28 on the 2 × 2 torus**, at A15's Δτ set, against ED and read by V1's rules: six walkers, 100,000 measurements per walker and Δτ.
  - **Outcomes:**
    - Admitted if T0 holds, T1 passes on both lattices, and T2 has no failing element and its G1 and G2 elements pass. T2's double-occupancy and Σ elements are reported. If they read protocol failed, they do not block admission. The 19.28 G3, G4 and S1 comparisons then read as A5 reads them.
    - A failing T2 element is a pipeline bug (V1's rule), fixed and rerun before admission.
    - Not admitted if T1 fails on a lattice, or is still inconclusive after its extension. Then option 2 applies: the βt = 19.28 ladder runs for DGA2-M without a DQMC reference, labelled unreferenced, and the step-1 check is decided at βt = 9.64 alone.
  - Test cost: about 7 core-hours on WSL.
  - **Read (4 × 4): not admitted.**
    - T0 holds: |sign − 1| ≤ 8.8 × 10⁻¹³ and |S_xx − S_zz| ≤ 4.4 × 10⁻¹⁶.
    - T1 read inconclusive at 10,000 measurements per walker, and again after the extension to 20,000 per walker. Five of the six E2 elements stay inconclusive; S_zz at (π/2, π/2) passes. No difference is resolved (all within 1.4σ), and the walker test is clean (smallest p 0.12).
    - So option 2 applies: the βt = 19.28 ladder runs unreferenced for DGA2-M, and the step-1 check is decided at βt = 9.64.
    - Reading: the density field shows no start dependence. The test lacked the power to bound one at 5% of the value (2σ band) at (π, π) and (π, 0), where the errors are 2.5–5% of the value. The numerics layer is unresolved, not refuted.
    - Option 2 stands for step 1, with no further admission test inside it. A powered admission test would be a new registration with fresh runs under a later step.
    - T1 on 8 × 8 and T2 run to completion and are recorded as informational. They decide nothing.
    - Informational 8 × 8 T1 at 10,000 measurements per walker was inconclusive. The sign, within-walker plateau and walker tests passed. Only equal-time S_zz(π, 0) bounded the start difference at 5% (one of eight elements). The run omitted the transverse estimator.
    - Informational density-field T2 on 2 × 2 read **protocol failed**. The run protocol and walker tests passed. All eight G1 elements and G4 passed. G2 gave E₃(π, 0) = 2.274 ± 0.038 against 2.300 from ED, and G3 gave d = 0.06240 ± 0.00415 against 0.05861. Both fell outside a third of their gate with pulls below 1σ. Supplementary S2 agreed on the gapped classification but missed the 3σ pass condition. The 290 K ladder therefore keeps its previously registered unreferenced status.
  - The spin-field βt = 19.28 data stay as the record of A9's finding: the A9 run, and the 2 × 2 V1 at 19.28, read under the registration it ran under.
    - On those runs, the rotation-invariant estimator (2χ_xx + χ_zz)/3 is reported wherever χ_xx was measured.
    - On the A9 run, Néel-start walkers give 55.8 ± 2.4 at (π, π) against χ_zz = 134 ± 5. The random-start transverse estimator is too heavy-tailed to read (59.7 ± 14.8).
  - V1's fail bound from now on uses a family of five comparisons:
    - 2 × 2 and 4 × 2 at βt = 9.64 (already read, with z = 3.17 and 3.35);
    - A15's 4 × 2 rerun;
    - T2;
    - the spin-field 2 × 2 at 19.28.
- **A14, DMFT inputs.**
  - The 9.64 extension's registered "fail" stands. Its reading: the rule's σ, the scatter over √6, ignored the autocorrelation of successive iterations (≈ 0.9 per iteration at mixing 0.5), so the remaining 1.5% gap is within the loops' noise.
  - For that numerics-layer reason, not as a result, the extended loops replace the registered fallback as the βt = 9.64 production inputs: gated, the U = 0 seed's extended loop; A12 partner, the atomic seed's. At 19.28 they are coolA (gated) and coolB (partner).
  - **Polish:** each of the four loops continues from its last iteration (readold) for 8 iterations, without replicas, at 5 × the measurements per rank of its last stage (3 × 10⁷ at 9.64, 2 × 10⁷ at 19.28).
    - At 9.64 the new iteration enters in full (w2dynamics `mixing` = 0, the old share). At 19.28 it enters at half weight (`mixing` = 0.5), which damps the larger per-iteration noise there.
    - About 9 core-hours on bunny. A12 then measures δ_loop as registered.
  - **Read after the polish, per loop:** D1 (corrected as below) and D4 on the last iteration. Reported, not gated: the gated-minus-partner difference of the last iterations and of the last-six means, in units of the corrected σ.
  - A loop failing D1 runs 8 more iterations once. If it fails again, it goes to the lead before ladder production.
  - **Autocorrelation-corrected σ**, for every convergence or branch statistic on a DMFT iteration series from now on (`obsfile.ar1_series`):
    - Model: the series is AR(1) with lag-1 autocorrelation ρ = m + (1 − m)J. Here m is the loop's old share and J the contraction of the DMFT map at that β.
      - J = 0.82 at 9.64, from the extended loops' gap closing: 0.91 per iteration at m = 0.5.
      - J = 0.70 at 19.28, from the atomic seed's approach: 0.79 per iteration at m = 0.3.
      - The series' own lag-1 estimates (0.4–0.6) are biased low at these lengths.
      - At the polish settings ρ = 0.82 and 0.85, so the integrated autocorrelation time τ_int = (1 + ρ)/(2(1 − ρ)) is 5.1 and 6.2 iterations.
    - One iteration's error is the stationary σ_x: the sample variance divided by its AR(1) expectation factor.
    - A mean of n iterations has σ² = (σ_x²/n)[1 + 2Σ_k(1 − k/n)ρ^k].
    - D1's slope statistic is read against its own null distribution, simulated for stationary Gaussian AR(1) series with that ρ and n. Measured false-alarm rate at p < 0.01: 0.011 at ρ = 0, 0.82 and 0.85. The ordinary least-squares D1 fires in 0.106 at ρ = 0.82.
    - The price: 6 iterations resolve only large drifts. The power is 11–14% for a drift of 0.5 σ_x per iteration.
  - **Polish outcome with A17.** All four loops passed D1 (p ≥ 0.01) and D4 at iteration eight. No additional polish is triggered. The ladder still has to propagate the difference between its two inputs through A12.

    | βt | Loop | D1 p | Final filling | Im Σ_imp(iν₀)/t |
    |---|---|---:|---:|---:|
    | 9.64 | metal | 0.0329 | 1.000273 | −26.865 |
    | 9.64 | atomic | 0.1723 | 1.000004 | −27.512 |
    | 19.28 | coolA | 0.1076 | 0.999869 | −50.020 |
    | 19.28 | coolB | 0.3783 | 1.000034 | −50.414 |

    Gated minus partner in combined A17 standard errors, given as (last iteration, last-six mean). At 9.64 the self-energy differences were (+1.53, +1.97) and the double-occupancy differences (+0.62, +0.11). At 19.28 they were (+0.20, +0.20) and (−1.30, −1.38), respectively.
- **A15, Δτ set.**
  - Why: V1's per-Δτ values on the 4 × 2 torus. The time-displaced χ_m(iΩ_m) is not quadratic over Δτ = 0.05–0.10, which leaves 1–2% after the Δτ² extrapolation.
  - What changes: Δτ = 0.0502, 0.0377 and 0.0251 at both temperatures (L_τ = 192, 256, 384 at βt = 9.64; 384, 512, 768 at 19.28), replacing the registered set.
    - The Δτ² extrapolation, its p-value fallback and the starting allocation of measurements are unchanged.
  - The chunk's L_τ = 96 run (8 × 8, βt = 9.64) serves the cost projection and is kept for the contingency below. Its L_τ = 192 run is the largest production Δτ. Its L_τ = 128 run was dropped before it started.
  - **Confirmation before any 8 × 8 production:** V1 on the 4 × 2 torus at βt = 9.64 with this set, at the statistics of the first 4 × 2 run (six walkers per Δτ), read by V1's rules.
    - The first 4 × 2 run's L_τ = 192 data are reused: same Δτ and statistics. L_τ = 256 and 384 are new, about 9 core-hours (`manifest_v1_bunny.json`, extrapolated file `v1_4x2_b9p64_a15`).
    - pass: 8 × 8 production goes ahead.
    - A failing element: a fit with a Δτ⁴ term is registered and reported to the lead before 8 × 8 production.
    - protocol failed with no failing element: every walker is extended to twice its measurements and V1 is read again. If it is protocol failed again, the per-Δτ table goes to the lead before 8 × 8 production.
  - **First A15 read, 4 × 2 at 580 K: protocol failed, zero failing elements.** Of the 21 deciding G1–G4 elements, 15 passed. The maximum absolute pull was 2.67σ against a 3.49σ fail bound. The registered DQMC protocol and walker checks passed after the current reducer recovered the spin-field label from all six original L_τ = 192 walker records. The original extrapolation omitted that label. The [per-step values and errors](results/a15-first-time-steps.csv) cover every deciding element. Both extrapolations and their reduced inputs are preserved under `~/.cache/dga21b/v1/a15_first_read` on bunny.

    | Elements outside the V1 pass band | DQMC minus ED | Pull |
    |---|---:|---:|
    | G1 χ(π, 0), m = 0–3 | +6.06% to +6.66% | +1.49 to +1.65 |
    | G2 E₃(0, π) | +1.34% | +2.34 |
    | G3 double occupancy | −1.42% | −1.26 |

    Two bins dominate the sample variance at the finer steps. For L_τ = 256, walker 3 bin 196 accounts for 99.83% of the variance in d and 91–96% in χ(π, 0) across the four frequencies. At L_τ = 384, walker 5 bin 135 accounts for 99.69% and 80–89%, respectively. These fractions use each bin’s squared deviation from its run mean divided by the sum across all retained bins. All bins enter the registered read. A shared statistical excursion across frequencies can produce the four G1 discrepancies. This run alone cannot establish a systematic time-step bias.
  - **Registered extension.** `dga21b-v1-double` resumes the 18 walkers from 500,000 to 1,000,000 generated measurements each. Four initial bins per walker are skipped once. The three source runs cost 11.39 core-hours on the first pass. The validation ledger has a cumulative 42 core-hour cap, and the production ledger has a cumulative 250 core-hour cap including the earlier chunk. Both count toward the 320 core-hour QMC share. A15 determines whether the 8 × 8 run can start.
  - **Doubled A15 read: protocol failed.** Sixteen of 21 deciding elements passed, including both gated energies. Four χ(π, 0) elements and double occupancy exceeded their agreement bands. No deciding element reached the failure threshold. [Per-step values](results/a15-doubled-time-steps.csv).
  - **Paired-bin stability diagnostic: failed at (π, 0).** The pre-read criterion required a maximum single-bin E₃ shift below 1% of its full value and a maximum single-bin jackknife variance share below 50% for both r₃ and E₃ at every step. Deleting each of 2,376 retained bins in turn reproduced the stored estimates and standard errors. At 256 slices, walker 3 bin 196 moved E₃ by 0.93% and accounted for 64.1% of r₃ variance and 63.8% of E₃ variance. The 192- and 384-slice checks and the (0, π) cross-check met both criteria. The ratio suppresses some amplitude fluctuations, but its estimated precision at the intermediate step depends strongly on one bin. The fresh ratio validation and 8 × 8 production remain gated. [Bin influences](results/a15-doubled-bin-influence.csv).
  - [Finite-step exact references, transition weights and bounded spin-field pilot](code/checks/field_ratio/) locate the susceptibility discrepancy in the sampled result and provide an alternate estimator for independent validation.
- **A16, F1's family.**
  - What changes: F1 tests Im Σ(k, iν_n) > 0 for n = 0–3 at every irreducible k, and χ_m(q, iΩ_m) ≤ 0 for m = 0–3 at every irreducible q ≠ 0. Each test is a one-sided Student t with (replicas − 1) degrees of freedom, Šidák at 5% over this family.
  - A7's r_m range and monotonicity tests are reported, not flagged.
  - At six replicas the family has 116 tests on 8 × 8 and 44 on 4 × 4. F1 then fires at 7.1σ and 5.7σ respectively (12–14σ before).
- **A17, the autocorrelation of the stored DMFT iterations** (independent review of A13–A16; registered before any read under A14).
  - Why: the stored iterations (w2dynamics `siw`, `occ`) are the solver's raw output y_n = J x_n + ε_n, not the mixed input x_n. Under A14's own linear model x is AR(1) with ρ = m + (1 − m)J, but y is ARMA(1, 1).
    - Its autocorrelation is r(k) = r₁ρ^(k−1), with r₁ = [J²ρV + J(1 − m)] / [J²V + 1] and V = (1 − m)²/(1 − ρ²).
    - At m = 0 (the 9.64 polish) r₁ = ρ, so A14 is exact there. At the 19.28 polish (m = 0.5) r₁ = 0.50, not 0.85.
  - What changes: σ_x, σ_mean, D1's slope variance and its simulated null use r(k) (`[ladder.A17]`, `obsfile.iteration_autocorrelation`).
  - Measured on simulated raw-output series (n = 6, p < 0.01):
    - A17's false-alarm rate is 0.009–0.010 at both β, with unbiased σ_x and σ_mean.
    - A14's AR(1) gives 0.0014 at 19.28 (m = 0.5) and overstates σ_x by 1.4× and σ_mean by 1.7×.
    - D1's power at a drift of 0.5 σ_x per iteration is 12–13% at both β under A17, against 2.4% under A14 at 19.28.
  - The double occupancy of the iterations uses the same autocorrelation as an approximation: it responds to the fed-back Σ with its own coefficient, and its noise is only partly correlated with Σ's. Only linear mixing is read: a DIIS loop is refused. A series with no spread is untestable and fails D1.
  - The polish starts from the old loop's last iteration, which carries 5 × the noise variance of a polish iteration, so iterations 3–8 still relax. In simulation this raises D1's false-alarm rate to 0.013–0.016 and σ_x by 5%. That is real non-convergence at the new precision, and the one-rerun rule absorbs it.
- **Implementation notes from the same review** (no registered rule changes):
  - T0 is read on every bin. `ergodicity` reports pass or fail per identity, and a T0 failure makes its outcome fail. `compare.py` checks the sign of every density-field Δτ run (T2 and production, stricter than A13's admission-only T0; a run reduced before the key existed is re-reduced).
  - The S_xx − S_zz identity is checked on the real parts of the per-bin correlations.
  - T2's walkers write 204 bins of 500, so that 100,000 measurements per walker are read after the 4 skipped bins.
  - SmoQyDQMC's single-G local update records the last stabilization interval's δG, not the sweep's maximum. The density path's `dG_last` is that value, together with the full-τ maximum from the time-displaced measurement.
  - F1's non-finite count excludes r, which A16 reports only.
  - `project_cost.py` scales the statistical error alone. The quadrature error and the Trotter systematic do not fall with statistics, so they reduce the room under the target.
  - Reads made before an amendment are reproduced with the code and `gates.toml` of the commit they were read at. Under the current gates, A15's L_τ set and A13's field mark those files protocol failed.

## Scope

A control and a baseline, never our scored prediction: the one-band exchange scale is uncalibrated (see Hamiltonian). The t-only validation does not validate t′, t″ or V₁.

## Running

Step 1 runs on bunny with all 12 threads, 8 GiB in total, ceiling 500 core-hours; development and checks on WSL CPUs 28–31 with 6 GiB. Code on branch `unit/dga21b-code`, the unit on `unit/dga21b`; bunny worktree `~/workspace/sc-dga21b-run`, raw outputs under `~/.cache/dga21b`. Julia environment: [`compute/julia`](../../compute/julia/setup.sh).

| systemd unit | Machine | What |
|---|---|---|
| `dga21b-julia-setup` | bunny | Julia environment build |
| `dga21b-ref-varney` | bunny | R1 runs |
| `dga21b-ref-sengupta` | WSL | R2 runs |
| `dga21b-timing` | bunny | DQMC timing pilot, 8 × 8 and 4 × 4 at U/t = 9.9 (200 measurements; not a reference) |
| `dga21b-plateau-sim`, `-sim2` | WSL | Synthetic false-alarm rates of A3 and A6 (`code/plateau_threshold.py`) |
| `dga21b-dmft` | bunny | DMFT seed and convergence study, 8 × 8, both β (`code/configs/manifest_dmft_study_bunny.json`; CPUs 0–2, 6–8; 3 GB) |
| `dga21b-v1` | bunny | V1 at the funded statistics (`code/configs/manifest_v1_bunny.json`; CPUs 3–5, 9–11; 5 GB) |
| `dga21b-plateau-sim3` | WSL | A3's false-alarm rates with the exact law (A10) |
| `dga21b-a8test` | WSL | Execution check of A8 and the copied DMFT loop on 2 × 2 (not a result) |
| `dga21b-dqmc` | bunny | DQMC chunk, 8 × 8, βt = 9.64, three Δτ, six walkers with alternating starts, for the cost projection (`code/configs/manifest_dqmc_L8_chunk_bunny.json`; CPUs 0–2, 6–8; 3 GB) |
| `dga21b-a9` | WSL | A9 ergodicity run, 8 × 8, βt = 19.28, L_τ = 192, two random and two Néel walkers (`code/configs/manifest_a9_wsl.json`; CPUs 28–31; 5 GB) |
| `dga21b-polish` | bunny | A14 polish of the four production DMFT loops (`code/configs/manifest_polish_bunny.json`; CPUs 0–2, 6–8; 3 GB) |
| `dga21b-dqmc` (production) | bunny | DQMC production at βt = 9.64, 8 × 8 then 4 × 4, in stages; same root and ledger as the chunk (`code/configs/manifest_prod_bunny.json`; CPUs 0–11; 8 GB) |
| `dga21b-a13` | WSL | A13 admission test: T1 on 4 × 4 and 8 × 8 and T2 on 2 × 2, density field, βt = 19.28 (`code/configs/manifest_a13_wsl.json`; CPUs 28–31; 5.5 GB) |

## Reproduce the completed controls

Use the unit branch and its `gates.toml`. From `code/` on bunny, set `v=$HOME/.cache/dga21b/v1`, `p=$HOME/.cache/dga21b/polish` and `py=$HOME/workspace/superconductor/.compute/envs/b/bin/python`. Run analysis inside the unit’s allocated CPU and memory scope.

```bash
"$py" compare.py --mode v1 --reference "$v/ed_4x2_b9p64/obs_ed.h5" --test "$v/a15_first_read/obs.h5"
"$py" checks/v1_time_steps.py "$v/a15_first_read/comparison.json" "$v/a15_first_read/lt192_current.h5" "$v/a15_first_read/lt256.h5" "$v/a15_first_read/lt384.h5"
"$py" checks/dmft_study.py "$p/pol_L8_b9p64_metal" "$p/pol_L8_b9p64_atomic"
"$py" checks/dmft_study.py "$p/pol_L8_b19p28_coolA" "$p/pol_L8_b19p28_coolB"
```

The `dga21b-a15-read.path` user unit on bunny triggers [the validation read](code/finish_a15_bunny.sh) when the doubled extrapolation exists. The reader waits for the campaign ledger, verifies all hopping matrices, and saves `comparison.json` and `time_steps.csv` beside the doubled `obs.h5`. A V1 pass launches the stage-1 manifest. Either other verdict leaves production gated for the registered lead read.
