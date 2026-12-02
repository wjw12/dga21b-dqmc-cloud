# Half-filled t-only square-lattice Hubbard model with SmoQyDQMC, for the published-reference
# reproductions (Varney 2009, Sengupta 2002). Adapted from SmoQyDQMC's tutorials/hubbard_square.jl:
# symmetric Trotter propagator, exact (non-checkerboard) kinetic exponential, adaptive stabilization
# interval (δG ≤ 1e-6), particle-hole symmetric
# U(n_up - 1/2)(n_dn - 1/2), mu = 0, t = 1. Measures the double occupancy, the equal-time spin_z
# correlation and, if integrated = 1, the integrated spin_z correlation chi(q) = int_0^beta C(q, tau).
#
# usage: julia smoqy_hubbard.jl sID L U beta dtau N_therm N_meas N_bins seed integrated outdir
using SmoQyDQMC
import SmoQyDQMC.LatticeUtilities as lu
import SmoQyDQMC.JDQMCFramework as dqmcf
using Random, Printf, LinearAlgebra

function run(sID, L, U, β, Δτ, N_therm, N_meas, N_bins, seed, integrated, outdir)
    BLAS.set_num_threads(1)
    prefix = @sprintf "hub_L%d_U%.2f_b%.3f_dt%.4f" L U β Δτ
    info = SimulationInfo(filepath = outdir, datafolder_prefix = prefix,
                          write_bins_concurrent = false, sID = sID)
    initialize_datafolder(info)
    rng = Xoshiro(seed)
    meta = Dict{String,Any}("seed" => seed, "N_therm" => N_therm, "N_meas" => N_meas,
                            "N_bins" => N_bins, "symmetric" => true, "checkerboard" => false,
                            "local_acceptance_rate" => 0.0, "reflection_acceptance_rate" => 0.0)
    n_stab, δG_max = 5, 1e-6   # n_stab is decremented whenever δG > δG_max

    uc = lu.UnitCell(lattice_vecs = [[1.0, 0.0], [0.0, 1.0]], basis_vecs = [[0.0, 0.0]])
    lat = lu.Lattice(L = [L, L], periodic = [true, true])
    geom = ModelGeometry(uc, lat)
    bx = lu.Bond(orbitals = (1, 1), displacement = [1, 0]); add_bond!(geom, bx)
    by = lu.Bond(orbitals = (1, 1), displacement = [0, 1]); add_bond!(geom, by)
    tb = TightBindingModel(model_geometry = geom, t_bonds = [bx, by], t_mean = [1.0, 1.0],
                           t_std = [0.0, 0.0], ϵ_mean = [0.0], ϵ_std = [0.0], μ = 0.0)
    hub = HubbardModel(ph_sym_form = true, U_orbital = [1], U_mean = [U], U_std = [0.0])
    model_summary(simulation_info = info, β = β, Δτ = Δτ, model_geometry = geom,
                  tight_binding_model = tb, interactions = (hub,))
    tbp = TightBindingParameters(tight_binding_model = tb, model_geometry = geom, rng = rng)
    hp = HubbardParameters(model_geometry = geom, hubbard_model = hub, rng = rng)
    hst = HubbardSpinHirschHST(β = β, Δτ = Δτ, hubbard_parameters = hp, rng = rng)

    mc = initialize_measurement_container(geom, β, Δτ)
    initialize_measurements!(mc, tb)
    initialize_measurements!(mc, hub)
    initialize_correlation_measurements!(measurement_container = mc, model_geometry = geom,
        correlation = "spin_z", time_displaced = false, integrated = integrated, pairs = [(1, 1)])

    fpi_up = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ,
                                 forced_complex_potential = false, forced_complex_kinetic = false)
    fpi_dn = FermionPathIntegral(tight_binding_parameters = tbp, β = β, Δτ = Δτ,
                                 forced_complex_potential = false, forced_complex_kinetic = false)
    initialize!(fpi_up, fpi_dn, hp)
    initialize!(fpi_up, fpi_dn, hst)
    Bup = initialize_propagators(fpi_up, symmetric = true, checkerboard = false)
    Bdn = initialize_propagators(fpi_dn, symmetric = true, checkerboard = false)
    fgc_up = dqmcf.FermionGreensCalculator(Bup, β, Δτ, n_stab)
    fgc_dn = dqmcf.FermionGreensCalculator(Bdn, β, Δτ, n_stab)
    fgc_up_alt = dqmcf.FermionGreensCalculator(fgc_up)
    fgc_dn_alt = dqmcf.FermionGreensCalculator(fgc_dn)
    Gup = zeros(eltype(Bup[1]), size(Bup[1])); Gdn = zeros(eltype(Bdn[1]), size(Bdn[1]))
    logdetGup, sgndetGup = dqmcf.calculate_equaltime_greens!(Gup, fgc_up)
    logdetGdn, sgndetGdn = dqmcf.calculate_equaltime_greens!(Gdn, fgc_dn)
    Gup_ττ, Gup_τ0, Gup_0τ = similar(Gup), similar(Gup), similar(Gup)
    Gdn_ττ, Gdn_τ0, Gdn_0τ = similar(Gdn), similar(Gdn), similar(Gdn)
    δG, δθ = zero(logdetGup), zero(logdetGup)

    function sweep!()
        (acc, logdetGup, sgndetGup, logdetGdn, sgndetGdn) = reflection_update!(
            Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst,
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            fermion_greens_calculator_up_alt = fgc_up_alt, fermion_greens_calculator_dn_alt = fgc_dn_alt,
            Bup = Bup, Bdn = Bdn, rng = rng)
        meta["reflection_acceptance_rate"] += acc
        (ar, logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = local_updates!(
            Gup, logdetGup, sgndetGup, Gdn, logdetGdn, sgndetGdn, hst,
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            Bup = Bup, Bdn = Bdn, δG_max = δG_max, δG = δG, δθ = δθ, rng = rng,
            update_stabilization_frequency = true)
        meta["local_acceptance_rate"] += ar
    end

    t0 = time()
    for _ in 1:N_therm
        sweep!()
    end
    δG, δθ = zero(logdetGup), zero(logdetGup)
    bin_size = N_meas ÷ N_bins
    for m in 1:N_meas
        sweep!()
        (logdetGup, sgndetGup, logdetGdn, sgndetGdn, δG, δθ) = make_measurements!(mc,
            logdetGup, sgndetGup, Gup, Gup_ττ, Gup_τ0, Gup_0τ,
            logdetGdn, sgndetGdn, Gdn, Gdn_ττ, Gdn_τ0, Gdn_0τ,
            fermion_path_integral_up = fpi_up, fermion_path_integral_dn = fpi_dn,
            fermion_greens_calculator_up = fgc_up, fermion_greens_calculator_dn = fgc_dn,
            Bup = Bup, Bdn = Bdn, δG_max = δG_max, δG = δG, δθ = δθ,
            model_geometry = geom, tight_binding_parameters = tbp,
            coupling_parameters = (hp, hst))
        write_measurements!(measurement_container = mc, simulation_info = info,
            model_geometry = geom, measurement = m, bin_size = bin_size, Δτ = Δτ)
    end
    merge_bins(info)
    meta["local_acceptance_rate"] /= (N_therm + N_meas)
    meta["reflection_acceptance_rate"] /= (N_therm + N_meas)
    meta["dG"] = δG
    meta["n_stab_final"] = fgc_up.n_stab
    meta["wall_seconds"] = time() - t0
    save_simulation_info(info, meta)
    process_measurements(datafolder = info.datafolder, n_bins = N_bins, export_to_csv = true,
                         scientific_notation = true, decimals = 10, delimiter = " ")
    println(info.datafolder, " wall ", round(time() - t0, digits = 1), " s, dG ", δG, ", n_stab ", fgc_up.n_stab)
end

a = ARGS
run(parse(Int, a[1]), parse(Int, a[2]), parse(Float64, a[3]), parse(Float64, a[4]),
    parse(Float64, a[5]), parse(Int, a[6]), parse(Int, a[7]), parse(Int, a[8]),
    parse(Int, a[9]), parse(Int, a[10]) == 1, a[11])
