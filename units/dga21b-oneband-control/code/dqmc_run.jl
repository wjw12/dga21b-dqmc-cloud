# Determinant QMC of the half-filled t-only Hubbard model on an Lx x Ly periodic lattice (SmoQyDQMC.jl), one walker
# per process.
#
#   julia dqmc_run.jl --out DIR --walker W --L 4 [--Ly 4] --U 9.9 --beta 9.6 (--ltau 192 | --dtau 0.05) --seed 1
#                     --ntherm 2000 --nbins 40 --binsize 50 [--nupdates 1] [--nreflect 1] [--nswap 0]
#                     [--nstab 8] [--dgmax 1e-6] [--checkpoint-min 10] [--spinx 0] [--mu 0.0] [--start hot|neel|uniform]
#                     [--hst spin|density]
#
# Model: H = sum_k eps_k n_k + U sum_i (n_up - 1/2)(n_dn - 1/2), eps_k = -2 t (cos kx + cos ky) on the torus momenta,
# t = 1; mu = 0 is half filling (this is mu = U/2 in the U n_up n_dn convention of obsfile.py). SmoQyDQMC enters a
# bond that wraps onto itself once (measured: a 2-site-wide torus gets -t between the two sites), while the lattice
# sum of eps_k gives -2t there, so the hopping amplitude is doubled along a direction of length 2. Spin-channel Hirsch (Ising) fields (default; --hst density below), symmetric Trotter
# splitting B = e^{-dtau K/2} e^{-dtau V} e^{-dtau K/2}, exact (dense) exponential of the hopping matrix. The number
# of time slices is --ltau (even), or else ceil(beta / dtau) rounded up to an even number; dtau = beta / L_tau, so
# beta is exact.
#
# --start: the Hirsch fields of a fresh walker are random (hot, default) or the checkerboard s(i, tau) = (-1)^(ix + iy)
# at every tau (neel: a z-polarized Neel start, amendment A9), before thermalization. With --hst density the field
# carries no spin, so the ordered start is uniform (s = +1 at every site and tau); neel is refused there.
#
# --hst density (amendment A13): density-channel Hirsch fields (SmoQyDQMC HubbardDensityHirschHST), imaginary coupling
# for U > 0, complex arithmetic. Both spins see the same field, so one Green function serves both (the spin-symmetric
# calls of SmoQyDQMC: weight e^{-S_b} det(M)^2), and every configuration is spin-rotation invariant: chi_xx = chi_yy =
# chi_zz configuration by configuration. At half filling on this bipartite lattice the weight is real and non-negative
# (particle-hole symmetry); GLOBAL/sgn records it. --nswap must be 0 there.
#
# One sweep = `nreflect` reflection updates, `nswap` swap updates and one local update of every field. A measurement
# follows every `nupdates` sweeps; `binsize` measurements make one bin; `nbins` bins are written.
#
# Output in DIR/w-<W>/ (W >= 1):
#   bins/pID-0/bin-<n>.h5   one HDF5 file per bin, written by SmoQyDQMC when the bin closes:
#                           CORRELATIONS/STANDARD/TIME-DISPLACED/{greens,spin_z[,spin_x]}/POSITION [x, y, l, pair],
#                           l = 0..L_tau (tau = l dtau), GLOBAL/{sgn,density,double_occ,...}, LOCAL/...
#   params.toml             the parameters of the run (dqmc_post.py reads beta, dtau, U from here)
#   kinetic.txt             the N x N hopping matrix K the propagators are built from (checks/check_hopping.py)
#   checkpoint_pID-0.jld2   state for resuming (fields, RNG, partial bin, counters); kept after completion
#   status.toml             progress, acceptance rates, wall times (s_per_sweep and s_per_measurement: steady state,
#                           without the compilation of the first calls); `complete = true` when all bins are written
# Resuming: run the same command again. A finished run is extended by raising --nbins (binsize must stay the same).
# Everything derived from the fields (potential matrices, propagators, stabilization factors, G) is rebuilt from
# scratch at the end of every bin and every `binsize` thermalization sweeps, and checkpoints are written only there
# (when --checkpoint-min has passed). A resumed walker therefore starts from the same fields, random-number state and
# stabilization interval as an uninterrupted one at that point, and writes bit-identical bins
# (checks/check_resume.py).

using SmoQyDQMC
import SmoQyDQMC.LatticeUtilities as lu
import SmoQyDQMC.JDQMCFramework as dqmcf

using LinearAlgebra
using Random
using Printf
using TOML

function parse_args(args)
    d = Dict{String,String}()
    i = 1
    while i <= length(args)
        startswith(args[i], "--") || error("expected --key value, got $(args[i])")
        d[args[i][3:end]] = args[i+1]
        i += 2
    end
    return d
end

getarg(d, k, default) = haskey(d, k) ? parse(typeof(default), d[k]) : default

function write_status(datafolder, status)
    tmp = joinpath(datafolder, "status.toml.tmp")
    open(tmp, "w") do io
        TOML.print(io, status, sorted = true)
    end
    mv(tmp, joinpath(datafolder, "status.toml"), force = true)
    return nothing
end

function run_walker(a)
    out = a["out"]
    walker = getarg(a, "walker", 1)
    Lx = getarg(a, "L", 4)
    Ly = getarg(a, "Ly", Lx)
    U = getarg(a, "U", 9.9)
    β = getarg(a, "beta", 9.6)
    Δτ_req = getarg(a, "dtau", 0.05)
    μ = getarg(a, "mu", 0.0)
    seed = getarg(a, "seed", 1)
    N_therm = getarg(a, "ntherm", 1000)
    N_bins = getarg(a, "nbins", 20)
    bin_size = getarg(a, "binsize", 50)
    N_updates = getarg(a, "nupdates", 1)
    N_reflect = getarg(a, "nreflect", 1)
    N_swap = getarg(a, "nswap", 0)
    n_stab = getarg(a, "nstab", 8)
    checkpoint_freq = 60.0 * getarg(a, "checkpoint-min", 10.0)
    spinx = getarg(a, "spinx", 0) != 0
    start = get(a, "start", "hot")
    hst = get(a, "hst", "spin")
    hst in ("spin", "density") || error("--hst is spin or density")
    dens = hst == "density"
    start in (dens ? ("hot", "uniform") : ("hot", "neel")) || error("--start is hot or neel (spin), hot or uniform (density)")
    (dens && N_swap != 0) && error("--nswap must be 0 with --hst density")
    δG_max = getarg(a, "dgmax", 1e-6)  # the stabilization interval is shortened whenever the error exceeds this
    walker >= 1 || error("--walker starts at 1")
    (Lx >= 2 && Ly >= 2) || error("Lx, Ly >= 2")

    Lτ = getarg(a, "ltau", 0)
    if Lτ == 0
        Lτ = ceil(Int, β / Δτ_req - 1e-9)
        Lτ += isodd(Lτ)
    end
    (Lτ > 0 && iseven(Lτ)) || error("--ltau must be even (G(k, beta/2) needs tau = beta/2 on the grid)")
    Δτ = β / Lτ
    N_measurements = N_bins * bin_size
    BLAS.set_num_threads(1)
    start_timestamp = time()

    mkpath(out)
    simulation_info = SimulationInfo(filepath = out, datafolder_prefix = "w", write_bins_concurrent = true, sID = walker, pID = 0)
    datafolder = simulation_info.datafolder
    have_checkpoint = any(isfile(joinpath(datafolder, f)) for f in ("checkpoint_pID-0.jld2", "checkpoint_new_pID-0.jld2", "checkpoint_old_pID-0.jld2"))
    simulation_info.resuming = have_checkpoint
    initialize_datafolder(simulation_info)

    params = Dict{String,Any}("Lx" => Lx, "Ly" => Ly, "U" => U, "beta" => β, "dtau" => Δτ, "L_tau" => Lτ, "mu" => μ,
        "t" => 1.0, "seed" => seed, "walker" => walker, "ntherm" => N_therm, "binsize" => bin_size,
        "nupdates" => N_updates, "nreflect" => N_reflect, "nswap" => N_swap, "nstab_init" => n_stab,
        "spinx" => spinx, "start" => start, "dgmax" => δG_max, "symmetric" => true, "checkerboard" => false, "hst" => dens ? "HubbardDensityHirschHST" : "HubbardSpinHirschHST",
        "smoqydqmc" => string(pkgversion(SmoQyDQMC)), "julia" => string(VERSION))

    save_field = getarg(a, "save-spin-field", 0) == 1
    params["save_spin_field"] = save_field
    if !simulation_info.resuming
        n_therm = 1
        n_measurements = 1
        rng = Xoshiro(seed)
        metadata = Dict{String,Any}("local_acceptance" => 0.0, "reflection_acceptance" => 0.0, "swap_acceptance" => 0.0,
            "n_sweeps" => 0, "wall_s_therm" => 0.0, "wall_s_meas" => 0.0)

        unit_cell = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
        lattice = lu.Lattice(L = [Lx, Ly], periodic = [true, true])
        model_geometry = ModelGeometry(unit_cell, lattice)
        bond_px = lu.Bond(orbitals = (1, 1), displacement = [1, 0])
        bond_py = lu.Bond(orbitals = (1, 1), displacement = [0, 1])
        add_bond!(model_geometry, bond_px)
        add_bond!(model_geometry, bond_py)
        tight_binding_model = TightBindingModel(model_geometry = model_geometry, t_bonds = [bond_px, bond_py],
            t_mean = [Lx == 2 ? 2.0 : 1.0, Ly == 2 ? 2.0 : 1.0], t_std = [0.0, 0.0], ϵ_mean = [0.0], ϵ_std = [0.0], μ = μ)
        hubbard_model = HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [U], U_std = [0.0])
        model_summary(simulation_info = simulation_info, β = β, Δτ = Δτ, model_geometry = model_geometry,
            tight_binding_model = tight_binding_model, interactions = (hubbard_model,))
        tight_binding_parameters = TightBindingParameters(tight_binding_model = tight_binding_model,
            model_geometry = model_geometry, rng = rng)
        hubbard_parameters = HubbardParameters(model_geometry = model_geometry, hubbard_model = hubbard_model, rng = rng)
        hst_parameters = dens ? HubbardDensityHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard_parameters, rng = rng) :
                                HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hubbard_parameters, rng = rng)
        size(hst_parameters.s, 2) == Lτ || error("HST has $(size(hst_parameters.s, 2)) slices, expected $Lτ")
        if start == "uniform"
            hst_parameters.s .= 1
        elseif start == "neel"  # row i of s is the U on site sites[i] = 1 + ix + Lx iy (one orbital); same field at every tau
            for (i, site) in enumerate(hst_parameters.sites)
                ix, iy = (site - 1) % Lx, (site - 1) ÷ Lx
                hst_parameters.s[i, :] .= iseven(ix + iy) ? 1 : -1
            end
        end

        measurement_container = initialize_measurement_container(model_geometry, β, Δτ)
        initialize_measurements!(measurement_container, tight_binding_model)
        initialize_measurements!(measurement_container, hubbard_model)
        initialize_correlation_measurements!(measurement_container = measurement_container, model_geometry = model_geometry,
            correlation = "greens", time_displaced = true, pairs = [(1, 1)])
        initialize_correlation_measurements!(measurement_container = measurement_container, model_geometry = model_geometry,
            correlation = "spin_z", time_displaced = true, integrated = true, pairs = [(1, 1)])
        if spinx
            initialize_correlation_measurements!(measurement_container = measurement_container, model_geometry = model_geometry,
                correlation = "spin_x", time_displaced = true, integrated = true, pairs = [(1, 1)])
        end
        open(joinpath(datafolder, "params.toml"), "w") do io
            TOML.print(io, params, sorted = true)
        end
        checkpoint_timestamp = write_jld2_checkpoint(simulation_info; checkpoint_freq = checkpoint_freq,
            start_timestamp = start_timestamp, n_therm, n_measurements, tight_binding_parameters, hubbard_parameters,
            hst_parameters, measurement_container, model_geometry, metadata, rng, params, n_stab)
    else
        checkpoint, checkpoint_timestamp = read_jld2_checkpoint(simulation_info)
        tight_binding_parameters = checkpoint["tight_binding_parameters"]
        hubbard_parameters = checkpoint["hubbard_parameters"]
        hst_parameters = checkpoint["hst_parameters"]
        measurement_container = checkpoint["measurement_container"]
        model_geometry = checkpoint["model_geometry"]
        metadata = checkpoint["metadata"]
        rng = checkpoint["rng"]
        n_therm = checkpoint["n_therm"]
        n_measurements = checkpoint["n_measurements"]
        haskey(checkpoint, "n_stab") && (n_stab = checkpoint["n_stab"])
        old = checkpoint["params"]
        for k in ("Lx", "Ly", "U", "beta", "L_tau", "mu", "seed", "ntherm", "binsize", "nupdates", "nreflect", "nswap", "spinx", "hst")
            old[k] == params[k] || error("resume with a different $k: checkpoint $(old[k]), command line $(params[k])")
        end
        get(old, "save_spin_field", false) == save_field || error("field capture differs from checkpoint")
        get(old, "start", "hot") == start || error("resume with a different start: checkpoint $(get(old, "start", "hot")), command line $start")
        @printf "resuming walker %d at thermalization sweep %d, measurement %d of %d\n" walker n_therm n_measurements N_measurements
    end
    if n_measurements > N_measurements
        println("walker $walker already complete ($(n_measurements - 1) measurements)")
        return nothing
    end

    local fermion_path_integral_up, fermion_path_integral_dn, Bup, Bdn
    local fermion_greens_calculator_up, fermion_greens_calculator_dn
    local fermion_greens_calculator_up_alt, fermion_greens_calculator_dn_alt
    local Gup, Gdn, logdetGup, sgndetGup, logdetGdn, sgndetGdn
    local Gup_ττ, Gup_τ0, Gup_0τ, Gdn_ττ, Gdn_τ0, Gdn_0τ, δG, δθ
    δG_worst = 0.0
    δG_last = 0.0

    # Build everything that derives from the fields, from scratch, with stabilization interval ns. Called at the
    # start (fresh or resumed) and at every resynchronization point, so both continue identically.
    function build!(ns)
        if dens  # one Green function for both spins (the *_up objects); the *_dn ones are not built
            fermion_path_integral_up = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ,
                forced_complex_potential = true)
            initialize!(fermion_path_integral_up, hubbard_parameters)
            initialize!(fermion_path_integral_up, hst_parameters)
            Bup = initialize_propagators(fermion_path_integral_up, symmetric = true, checkerboard = false)
            fermion_greens_calculator_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, ns)
            fermion_greens_calculator_up_alt = dqmcf.FermionGreensCalculator(fermion_greens_calculator_up)
            Gup = zeros(eltype(Bup[1]), size(Bup[1]))
            logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fermion_greens_calculator_up)
            Gup_ττ = similar(Gup); Gup_τ0 = similar(Gup); Gup_0τ = similar(Gup)
            δG = zero(logdetGup)
            δθ = zero(logdetGup)
            return nothing
        end
        fermion_path_integral_up = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
        fermion_path_integral_dn = FermionPathIntegral(tight_binding_parameters = tight_binding_parameters, β = β, Δτ = Δτ)
        initialize!(fermion_path_integral_up, fermion_path_integral_dn, hubbard_parameters)
        initialize!(fermion_path_integral_up, fermion_path_integral_dn, hst_parameters)
        Bup = initialize_propagators(fermion_path_integral_up, symmetric = true, checkerboard = false)
        Bdn = initialize_propagators(fermion_path_integral_dn, symmetric = true, checkerboard = false)
        fermion_greens_calculator_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, ns)
        fermion_greens_calculator_dn = dqmcf.FermionGreensCalculator(Bdn, β, Δτ, ns)
        fermion_greens_calculator_up_alt = dqmcf.FermionGreensCalculator(fermion_greens_calculator_up)
        fermion_greens_calculator_dn_alt = dqmcf.FermionGreensCalculator(fermion_greens_calculator_dn)
        Gup = zeros(eltype(Bup[1]), size(Bup[1]))
        Gdn = zeros(eltype(Bdn[1]), size(Bdn[1]))
        logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fermion_greens_calculator_up)
        logdetGdn, sgndetGdn = dqmcf.calculate_equaltime_greens!(Gdn, fermion_greens_calculator_dn)
        Gup_ττ = similar(Gup); Gup_τ0 = similar(Gup); Gup_0τ = similar(Gup)
        Gdn_ττ = similar(Gdn); Gdn_τ0 = similar(Gdn); Gdn_0τ = similar(Gdn)
        δG = zero(logdetGup)
        δθ = zero(logdetGup)
        return nothing
    end
    build!(n_stab)
    # the hopping matrix as the propagators build it (same function, same neighbor table and amplitudes)
    K_dump = zeros(eltype(fermion_path_integral_up.K), size(fermion_path_integral_up.K))
    dqmcf.build_hopping_matrix!(K_dump, fermion_path_integral_up.neighbor_table, fermion_path_integral_up.t[:, 1])
    open(joinpath(datafolder, "kinetic.txt"), "w") do io
        for i in 1:size(K_dump, 1)
            println(io, join((@sprintf("%.17g", real(x)) for x in K_dump[i, :]), " "))
        end
    end

    function sweep!()
        if dens
            for _ in 1:N_reflect
                (accepted, logdetGup, sgndetGup) = reflection_update!(Gup, logdetGup, sgndetGup, hst_parameters,
                    fermion_path_integral = fermion_path_integral_up, fermion_greens_calculator = fermion_greens_calculator_up,
                    fermion_greens_calculator_alt = fermion_greens_calculator_up_alt, B = Bup, rng = rng)
                metadata["reflection_acceptance"] += accepted / N_reflect
            end
            (acceptance_rate, logdetGup, sgndetGup, δG, δθ) = local_updates!(Gup, logdetGup, sgndetGup, hst_parameters,
                fermion_path_integral = fermion_path_integral_up, fermion_greens_calculator = fermion_greens_calculator_up,
                B = Bup, δG_max = δG_max, δG = δG, δθ = δθ, rng = rng, update_stabilization_frequency = true)
            metadata["local_acceptance"] += acceptance_rate
            metadata["n_sweeps"] += 1
            δG_worst = max(δG_worst, δG)
            δG_last = δG
            return nothing
        end
        for _ in 1:N_reflect
            (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = reflection_update!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst_parameters,
                fermion_path_integral_up = fermion_path_integral_up, fermion_path_integral_dn = fermion_path_integral_dn,
                fermion_greens_calculator_up = fermion_greens_calculator_up, fermion_greens_calculator_dn = fermion_greens_calculator_dn,
                fermion_greens_calculator_up_alt = fermion_greens_calculator_up_alt,
                fermion_greens_calculator_dn_alt = fermion_greens_calculator_dn_alt,
                Bup = Bup, Bdn = Bdn, rng = rng)
            metadata["reflection_acceptance"] += accepted / N_reflect
        end
        for _ in 1:N_swap
            (accepted, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = swap_update!(
                Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst_parameters,
                fermion_path_integral_up = fermion_path_integral_up, fermion_path_integral_dn = fermion_path_integral_dn,
                fermion_greens_calculator_up = fermion_greens_calculator_up, fermion_greens_calculator_dn = fermion_greens_calculator_dn,
                fermion_greens_calculator_up_alt = fermion_greens_calculator_up_alt,
                fermion_greens_calculator_dn_alt = fermion_greens_calculator_dn_alt,
                Bup = Bup, Bdn = Bdn, rng = rng)
            metadata["swap_acceptance"] += accepted / N_swap
        end
        (acceptance_rate, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
            Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst_parameters,
            fermion_path_integral_up = fermion_path_integral_up, fermion_path_integral_dn = fermion_path_integral_dn,
            fermion_greens_calculator_up = fermion_greens_calculator_up, fermion_greens_calculator_dn = fermion_greens_calculator_dn,
            Bup = Bup, Bdn = Bdn, δG_max = δG_max, δG = δG, δθ = δθ, rng = rng, update_stabilization_frequency = true)
        metadata["local_acceptance"] += acceptance_rate
        metadata["n_sweeps"] += 1
        δG_worst = max(δG_worst, δG)
        δG_last = δG
        return nothing
    end

    function status(complete, n_done)
        ns = max(metadata["n_sweeps"], 1)
        return Dict{String,Any}("complete" => complete, "measurements_done" => n_done, "bins_done" => n_done ÷ bin_size,
            "bins_requested" => N_bins, "n_sweeps" => metadata["n_sweeps"],
            "local_acceptance" => metadata["local_acceptance"] / ns,
            "reflection_acceptance" => metadata["reflection_acceptance"] / ns,
            "swap_acceptance" => metadata["swap_acceptance"] / ns,
            "wall_s_therm" => metadata["wall_s_therm"], "wall_s_meas" => metadata["wall_s_meas"],
            "n_stab" => fermion_greens_calculator_up.n_stab, "dG_last" => δG_last, "dG_worst_this_invocation" => δG_worst,
            "max_rss_GB" => Sys.maxrss() / 2^30,
            # steady state of this invocation (its first bin, which compiles, is left out)
            "s_per_sweep" => n_timed > 0 ? t_sweeps / (n_timed * N_updates) : -1.0,
            "s_per_measurement" => n_timed > 0 ? t_measure / n_timed : -1.0)
    end
    t_sweeps = 0.0
    t_measure = 0.0
    n_timed = 0

    t_last = time()
    for update in n_therm:N_therm
        sweep!()
        metadata["wall_s_therm"] += time() - t_last
        t_last = time()
        if update % bin_size == 0 || update == N_therm
            n_stab = fermion_greens_calculator_up.n_stab
            build!(n_stab)
            checkpoint_timestamp = write_jld2_checkpoint(simulation_info; checkpoint_timestamp = checkpoint_timestamp,
                checkpoint_freq = checkpoint_freq, start_timestamp = start_timestamp, n_therm = update + 1, n_measurements = 1,
                tight_binding_parameters, hubbard_parameters, hst_parameters, measurement_container, model_geometry,
                metadata, rng, params, n_stab)
        end
    end

    field_io = if save_field
        @assert !dens && hst_parameters.sites == collect(1:Lx*Ly)
        path = joinpath(datafolder, "fields.i8")
        offset = (n_measurements - 1) * Lx * Ly * Lτ
        io = open(path, offset == 0 ? "w" : "r+")
        filesize(path) >= offset || error("field capture shorter than checkpoint")
        seek(io, offset)
        io
    else
        nothing
    end
    for measurement in n_measurements:N_measurements
        t_a = time()
        for _ in 1:N_updates
            sweep!()
        end
        save_field && write(field_io, Int8.(hst_parameters.s))
        t_b = time()
        if dens
            (logdetGup, sgndetGup, δG, δθ) = make_measurements!(measurement_container,
                logdetGup, sgndetGup, Gup, Gup_ττ, Gup_τ0, Gup_0τ,
                fermion_path_integral = fermion_path_integral_up, fermion_greens_calculator = fermion_greens_calculator_up,
                B = Bup, δG_max = δG_max, δG = δG, δθ = δθ, model_geometry = model_geometry,
                tight_binding_parameters = tight_binding_parameters, coupling_parameters = (hubbard_parameters, hst_parameters))
        else
        (logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = make_measurements!(
            measurement_container,
            logdetGup, sgndetGup, Gup, Gup_ττ, Gup_τ0, Gup_0τ,
            logdetGdn, sgndetGdn, Gdn, Gdn_ττ, Gdn_τ0, Gdn_0τ,
            fermion_path_integral_up = fermion_path_integral_up, fermion_path_integral_dn = fermion_path_integral_dn,
            fermion_greens_calculator_up = fermion_greens_calculator_up, fermion_greens_calculator_dn = fermion_greens_calculator_dn,
            Bup = Bup, Bdn = Bdn, δG_max = δG_max, δG = δG, δθ = δθ,
            model_geometry = model_geometry, tight_binding_parameters = tight_binding_parameters,
            coupling_parameters = (hubbard_parameters, hst_parameters))
        end
        δG_worst = max(δG_worst, δG)
        δG_last = δG
        write_measurements!(measurement_container = measurement_container, simulation_info = simulation_info,
            model_geometry = model_geometry, measurement = measurement, bin_size = bin_size, Δτ = Δτ)
        last = measurement == N_measurements
        bin_closed = measurement % bin_size == 0
        if bin_closed
            n_stab = fermion_greens_calculator_up.n_stab
            build!(n_stab)
        end
        if measurement >= n_measurements + bin_size  # after the first bin of this invocation (compilation, first write)
            t_sweeps += t_b - t_a
            t_measure += time() - t_b  # with the rebuild at the end of a bin
            n_timed += 1
        end
        metadata["wall_s_meas"] += time() - t_last
        t_last = time()
        if bin_closed
            save_field && flush(field_io)
            # at the end of the run the checkpoint is always written (frequency 0), so a later call can extend the run
            checkpoint_timestamp = write_jld2_checkpoint(simulation_info; checkpoint_timestamp = checkpoint_timestamp,
                checkpoint_freq = last ? 0.0 : checkpoint_freq, start_timestamp = start_timestamp, n_therm = N_therm + 1,
                n_measurements = measurement + 1, tight_binding_parameters, hubbard_parameters, hst_parameters,
                measurement_container, model_geometry, metadata, rng, params, n_stab)
            write_status(datafolder, status(last, measurement))
        end
    end
    save_field && close(field_io)
    s = status(true, N_measurements)
    @printf "walker %d complete: %d bins of %d, local acceptance %.4f, reflection %.4f, therm %.1f s, meas %.1f s, n_stab %d, max rss %.2f GB\n" walker N_bins bin_size s["local_acceptance"] s["reflection_acceptance"] s["wall_s_therm"] s["wall_s_meas"] s["n_stab"] s["max_rss_GB"]
    return nothing
end

run_walker(parse_args(ARGS))
