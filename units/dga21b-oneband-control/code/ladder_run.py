#!/usr/bin/env python3
"""One-band ladder DGA (w2dynamics CT-HYB worm vertex -> DGAmore, Moriya 'sp' lambda correction) of the half-filled
t-only Hubbard model on an Lx x Ly k-grid, with the DMFT self-consistency on the same grid.

  ladder_run.py CONFIG.json            run the whole chain (resumable; every stage skips what its folder holds)

Run with the DGAmore venv's python (DGA_VENV_DIR/bin/python); machine paths come from the environment variables of
solvers/ladder-dga/phase2_lib.py (DGA_C_ENV, DGA_VENV_DIR, DGA_W2DYN_NFFT, DGA1_NCORES). The chain is that of
solvers/ladder-dga/run_g2_phase2.py (which reproduced schafer2021 at U = 2t on a 32 x 32 grid), with the lattice,
U, beta, boxes and statistics taken from the config, and these differences:
  - DMFT, G_loc[Sigma] and DGAmore all use the Lx x Ly grid of the config (a 2-site-wide grid is the torus with
    doubled axial hopping, eps_k = -2 t (cos kx + cos ky) at k in {0, pi});
  - the lambda-corrected chi_m(q, i Omega_m) and the uncorrected one (the DMFT ladder susceptibility) are kept, and
    everything is written in the common observable file (obsfile.py);
  - a DGAmore failure (for example no root of the lambda correction) is recorded in `finding.json` and reported;
    it is a result of the method at these parameters, not a crash to be retried.

CONFIG.json (defaults in DEFAULTS): tag, Lx, Ly, U, beta, box [niw_core, niv_core, niv_shell], n_replicas,
dmft_steps, dmft_nmeas, dmft_mixing, n1p, n2p, ncorr_1p, ncorr_2p, eta_pre_n, nu_cut, seed, work_root, out, and
  dmft_seed      "metal" (default: w2dynamics' own start, Sigma = 0, the U = 0 seed) or "atomic" (the DMFT loop starts
                 from Sigma = U/2 + (U^2/4)/(i nu), written into a one-iteration file it then reads)
  dmft_readold   path of the dmft.hdf5 of another run: the loop starts from its last Sigma, mapped onto this run's
                 Matsubara frequencies (the cooling path of the registered branch rule); overrides dmft_seed
  ph_symmetrize  true (default): Re Sigma_imp(i nu) = U/2, exact at half filling of the t-only model, is imposed on
                 the measured DMFT self-energy before it enters DGAmore (the measured deviation is recorded)
  dmft_estimator "legendre" (default: Dyson equation on the Legendre-filtered G, dmft_nleg coefficients) or "worm"
                 (each DMFT iteration measures G with the worm symmetric improved estimator, as the 1p stage does;
                 dmft_worm_eta fixes its worm weight, dmft_nmeas is per MPI rank)
  stop_after     null (default), "dmft" (stop after the DMFT loop: summary.json with its convergence numbers) or "1p":
                 stop after the 1p replicas and write summary.json with the DMFT convergence numbers (registered
                 criteria D1-D4, gates.toml [ladder.dmft_convergence]); no 2p stage, no DGAmore
  dmft_file      path of a converged dmft.hdf5 (another run's): copied as this run's DMFT solution, no DMFT loop
  replica_final_nmeas  null (default: every replica starts from the last iteration of the one DMFT loop, so all share
                 its hybridization and its noise) or a number of measurements: each replica first runs one DMFT
                 iteration of its own (worm estimator, mixing 0, its own seed) from the converged loop, and its 1p and
                 2p stages start from that, so the noise of the DMFT input enters the replica jackknife (amendment A8)
Stages in work_root/tag/: dmft/ -> dmft.hdf5; eta/ -> eta.json; rep<r>/ (1p and 2p worm runs); jk_all, jk_loo<i>
(DGAmore on the all-replica mean and on each leave-one-out mean); obs_ladder.h5 and summary.json.
Half filling: mu = U / 2 is fixed (particle-hole symmetry), no density search in DMFT; DGAmore re-solves mu for the
DMFT filling and the result is recorded (mu_dga, n_dga).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2] / "solvers" / "ladder-dga"))
import obsfile
import phase2_lib as L

DEFAULTS = {
    "box": [30, 30, 200], "n_replicas": 6, "dmft_steps": 20, "dmft_nmeas": 400_000, "dmft_mixing": 0.3,
    "n1p": 50_000_000, "n2p": 100_000_000, "ncorr_1p": 10, "ncorr_2p": 20, "eta_pre_n": 200_000,
    "nu_cut": None,  # moment tail of the DMFT self-energy above this frequency (units of t); default max(30, 3 U)
    "niv_file": 1024, "seed": 100_000, "nbos": 4, "nfer": 8, "work_root": None, "out": None,
    "dmft_seed": "metal", "dmft_readold": None, "ph_symmetrize": True,
    "dmft_estimator": "legendre", "dmft_nleg": 32, "dmft_worm_eta": None, "stop_after": None,
    "dmft_file": None, "replica_final_nmeas": None,
}


def load_config(path: Path) -> dict:
    cfg = {**DEFAULTS, **json.loads(Path(path).read_text())}
    for k in ("tag", "Lx", "Ly", "U", "beta"):
        assert k in cfg, f"config needs {k}"
    cfg["nu_cut"] = cfg["nu_cut"] or max(30.0, 3.0 * cfg["U"])
    assert cfg["dmft_seed"] in ("metal", "atomic"), cfg["dmft_seed"]
    assert cfg["dmft_estimator"] in ("legendre", "worm"), cfg["dmft_estimator"]
    assert cfg["dmft_estimator"] == "legendre" or cfg["dmft_worm_eta"], "dmft_estimator worm needs dmft_worm_eta"
    assert cfg["stop_after"] in (None, "dmft", "1p"), cfg["stop_after"]
    if cfg["dmft_readold"]:
        cfg["dmft_readold"] = str(Path(cfg["dmft_readold"]).expanduser().resolve())
    if cfg["dmft_file"]:
        cfg["dmft_file"] = str(Path(cfg["dmft_file"]).expanduser().resolve())
    cfg["work"] = Path(cfg["work_root"] or L.WORK_ROOT).expanduser() / cfg["tag"]
    cfg["out"] = Path(cfg["out"]).expanduser() if cfg["out"] else cfg["work"] / "obs_ladder.h5"
    return cfg


def n_cut(cfg) -> int:
    return int(np.ceil(cfg["nu_cut"] * cfg["beta"] / (2 * np.pi) - 0.5))


def write_hk(path: Path, lx: int, ly: int) -> None:
    ek = obsfile.eps_k(lx, ly)
    lines = [f"{lx * ly} 1 1"]
    for ix in range(lx):
        for iy in range(ly):
            lines += [f"{ix / lx:.12f} {iy / ly:.12f} 0.0", f"{ek[ix, iy]:.14e} 0.0"]
    path.write_text("\n".join(lines) + "\n")


def params(cfg: dict, kind: str, seed: int, nmeas: int, eta: float = 1.0, start: str | None = None, steps: int | None = None,
           old: str = "../dmft.hdf5", mixing: float | None = None, worm_dmft: bool | None = None) -> str:
    """w2dynamics parameter file. kind "dmft": the DMFT loop (worm estimator if cfg dmft_estimator is "worm" and steps
    is not given, or if worm_dmft is true, then with WormEta = eta); "1p", "2p": replica stages reading `old`."""
    u, beta, box = cfg["U"], cfg["beta"], cfg["box"]
    general = f"""[General]
DOS = ReadIn
HkFile = ../lattice.hk
beta = {beta:.12f}
NAt = 1
mu = {0.5 * u}
EPSN = 0.0
totdens = 1.0
magnetism = para
"""
    atoms = f"""[Atoms]
[[1]]
Hamiltonian = Density
Nd = 1
Udd = {u}
[QMC]
NSeed = {seed}
Niw = {max(300, n_cut(cfg) + 50)}
Ntau = 1000
"""
    if kind == "dmft":
        old_line = f"readold = -1\nfileold = {start}\nreadold_mapsiw = iomega\n" if start else ""
        head = general + old_line + f"""DMFTsteps = {cfg['dmft_steps'] if steps is None else steps}
mixing = {cfg['dmft_mixing'] if mixing is None else mixing}
StatisticSteps = 0
WormSteps = 0
"""
        if worm_dmft or (worm_dmft is None and cfg["dmft_estimator"] == "worm" and steps is None):
            weta = eta if worm_dmft else cfg["dmft_worm_eta"]
            return head + """SelfEnergy = symmetric_improved_worm
FTType = none_worm
FileNamePrefix = dmft
""" + atoms + f"""Nwarmups = 100000
Nwarmups2Plus = 100000
Nmeas = {nmeas}
PercentageWormInsert = 0.30
PercentageWormReplace = 0.10
WormEta = {weta:.8g}
WormSearchEta = 0
NCorr = {cfg['ncorr_1p']}
WormMeasQQ = 1
"""
        nleg = cfg["dmft_nleg"]
        return head + """SelfEnergy = dyson
FTType = legendre
FileNamePrefix = dmft
""" + atoms + f"""Nwarmups = 50000
Nmeas = {nmeas}
NCorr = 15
NLegMax = {max(60, nleg)}
NLegOrder = {nleg}
"""
    worm = f"""Nwarmups = 100000
Nwarmups2Plus = 100000
Nmeas = {nmeas}
PercentageWormInsert = 0.30
PercentageWormReplace = 0.10
WormEta = {eta:.8g}
WormSearchEta = 0
"""
    if kind == "1p":
        return general + f"""readold = -1
fileold = {old}
DMFTsteps = 1
StatisticSteps = 0
WormSteps = 0
SelfEnergy = symmetric_improved_worm
FTType = none_worm
FileNamePrefix = rep1p
""" + atoms + worm + f"""NCorr = {cfg['ncorr_1p']}
WormMeasQQ = 1
"""
    return general + f"""readold = -1
fileold = {old}
DMFTsteps = 0
StatisticSteps = 0
WormSteps = 1
FileNamePrefix = rep2p
""" + atoms + worm + f"""NCorr = {cfg['ncorr_2p']}
FourPnt = 8
N4iwf = {box[1]}
N4iwb = {box[0]}
WormMeasG4iw = 1
G4ph = 1
nfft_mode_g4iw = 0
Nbatchsize_nfft_worm = 1000000
WormPHConvention = 1
WormComponents = 1, 4, 7, 10, 13, 16
"""


def gloc(cfg: dict, siw: np.ndarray) -> np.ndarray:
    """Local lattice Green's function on the Lx x Ly grid for Sigma(i nu_n), n = -N..N-1."""
    niv = len(siw) // 2
    vn = (2 * np.arange(-niv, niv) + 1) * np.pi / cfg["beta"]
    ek = obsfile.eps_k(cfg["Lx"], cfg["Ly"]).reshape(-1, 1)
    return (1.0 / (1j * vn[None, :] + 0.5 * cfg["U"] - ek - siw[None, :])).mean(axis=0)


def tail_sigma(cfg: dict, siw_meas: np.ndarray) -> np.ndarray:
    """Sigma on niv_file frequencies: the measured values for |n| < n_cut (time-reversal symmetrized), the exact
    half-filling moments U/2 + (U^2/4)/(i nu) beyond (exact at all frequencies for the Hubbard atom)."""
    u, nf, ncut = cfg["U"], cfg["niv_file"], n_cut(cfg)
    nm = len(siw_meas) // 2
    assert ncut <= nm, f"n_cut {ncut} beyond the measured {nm} frequencies"
    vn = (2 * np.arange(-nf, nf) + 1) * np.pi / cfg["beta"]
    out = 0.5 * u + 0.25 * u**2 / (1j * vn)
    pos = 0.5 * (siw_meas[nm: nm + ncut] + np.conj(siw_meas[nm - ncut: nm][::-1]))
    if cfg["ph_symmetrize"]:
        pos = 0.5 * u + 1j * pos.imag
    out[nf: nf + ncut] = pos
    out[nf - ncut: nf] = np.conj(pos[::-1])
    return out


def write_1p(path: Path, cfg: dict, siw: np.ndarray, giw: np.ndarray) -> None:
    u = cfg["U"]
    with h5py.File(path, "w") as f1:
        c = f1.create_group(".config")
        for k, v in {"general.beta": cfg["beta"], "general.totdens": 1.0, "general.nat": 1, "qmc.niw": cfg["niv_file"],
                     "atoms.1.nd": 1, "atoms.1.np": 0, "atoms.1.udd": u, "atoms.1.jdd": 0.0, "atoms.1.vdd": 0.0}.items():
            c.attrs[k] = v
        dmft = f1.create_group("dmft-last")
        dmft.create_dataset("mu/value", data=0.5 * u)
        dmft.create_dataset("dc-latt/value", data=np.zeros((1, 2, 1, 2)))
        grp = dmft.create_group("ineq-001")
        grp.create_dataset("giw/value", data=np.stack([giw, giw])[None])
        grp.create_dataset("siw/value", data=np.stack([siw, siw])[None])
        grp.create_dataset("dc/value", data=np.zeros((1, 2)))
        rho1 = np.zeros((1, 2, 1, 2))
        rho1[0, 0, 0, 0] = rho1[0, 1, 0, 1] = 0.5
        grp.create_dataset("rho1/value", data=rho1)


def symmetries(cfg: dict) -> str:
    return '"two_dimensional_square"' if cfg["Lx"] == cfg["Ly"] else '["x-inv", "y-inv"]'


def dga_config(cfg: dict, out: Path, input_dir: Path) -> None:
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    box = cfg["box"]
    (out / "dga_config.yaml").write_text(f"""box_sizes:
  niw_core: {box[0]}
  niv_core: {box[1]}
  niv_shell: {box[2]}
lattice:
  symmetries: {symmetries(cfg)}
  type: "t_tp_tpp"
  hr_input: [1.0, 0.0, 0.0]
  interaction_type: "from_dmft"
  nk: [{cfg['Lx']}, {cfg['Ly']}, 1]
self_consistency:
  max_iter: 1
  mixing: 1.0
lambda_correction:
  perform_lambda_correction: True
  type: "sp"
dmft_input:
  type: "w2dyn"
  input_path: "{input_dir}"
  fname_1p: "1p.hdf5"
  fname_2p: "g4iw_sym.hdf5"
  n_ineq: 1
  ineq_ordering: [1]
output:
  output_path: "{out}"
  do_plotting: False
""")


def full_bz(cfg: dict, chi_irr: np.ndarray) -> np.ndarray:
    """chi[irreducible q, 0, 0, 0, 0, m] of DGAmore -> [ix, iy, m] on the full grid, by DGAmore's own map."""
    import dgamore.brillouin_zone as bz

    nk = (cfg["Lx"], cfg["Ly"], 1)
    kg = bz.KGrid(nk, bz.get_lattice_symmetries_from_string(symmetries(cfg).strip('"')))
    assert chi_irr.shape[0] == kg.nk_irr, (chi_irr.shape, kg.nk_irr)
    return chi_irr[:, 0, 0, 0, 0, :][np.asarray(kg.irrk_inv).ravel()].reshape(cfg["Lx"], cfg["Ly"], -1)


def dga_observables(cfg: dict, ldir: Path, log: Path) -> dict:
    u, beta, lx, ly = cfg["U"], cfg["beta"], cfg["Lx"], cfg["Ly"]
    nbos, nfer = cfg["nbos"], cfg["nfer"]
    sig = np.load(ldir / "sigma_dga.npy")[:, :, 0, 0, 0, :]  # [kx, ky, 2 niv], Hartree term included
    niv = sig.shape[-1] // 2
    vn = (2 * np.arange(-niv, niv) + 1) * np.pi / beta
    mu = float(np.ravel(np.load(ldir / "mu_history.npy"))[-1])
    g = 1.0 / (1j * vn[None, None, :] + mu - obsfile.eps_k(lx, ly)[:, :, None] - sig)
    # Galitskii-Migdal: U D = (U/2)(n/2) + T sum_nu <(Sigma - U/2) G>_k, tail -(U^2/4)/nu^2 beyond the stored box
    core = float(((sig - 0.5 * u) * g).mean(axis=(0, 1)).sum().real / beta)
    rem = beta / 4.0 - np.sum(1.0 / vn**2) / beta
    docc = (0.25 * u + core - 0.25 * u**2 * rem) / u if u > 0 else 0.25
    txt = log.read_text()
    fill = re.findall(r"Filling of the updated Green's function: ([0-9.]+)", txt)
    # G(k, beta/2) = (2 / beta) sum_{n >= 0} (-1)^n Im G(k, i nu_n). The sum over the stored frequencies is taken of
    # G - G_ref only, G_ref = 1 / (i nu - xi_k - (U^2/4) / (i nu)) with xi_k = eps_k - (mu - U/2): it has the same
    # high-frequency moments, and G_ref(beta/2) = -sum_pm a_pm / (2 cosh(beta z_pm / 2)) from its two poles z_pm.
    xi = obsfile.eps_k(lx, ly) - (mu - 0.5 * u)
    root = np.sqrt(0.25 * xi**2 + 0.25 * u**2)
    g_ref_half = 0.0
    for z, zo in ((0.5 * xi + root, 0.5 * xi - root), (0.5 * xi - root, 0.5 * xi + root)):
        res = np.where(root > 0, z / np.where(root > 0, z - zo, 1.0), 0.5)  # residue of the pole at z
        g_ref_half = g_ref_half - res * 0.5 / np.cosh(0.5 * beta * z)
    g_ref = 1.0 / (1j * vn[None, None, niv:] - xi[:, :, None] - 0.25 * u**2 / (1j * vn[None, None, niv:]))
    terms = (2.0 / beta) * (-1.0) ** np.arange(niv) * (g[:, :, niv:] - g_ref).imag
    g_half = -(g_ref_half + terms.sum(axis=-1))
    out = {"sigma": sig[:, :, niv: niv + nfer], "g": g[:, :, niv: niv + nfer], "docc": docc, "mu_dga": mu,
           "sigma_box": sig[:, :, niv:], "g_half": g_half, "g_half_truncation": float(np.abs(terms[:, :, -1]).max()),
           "density": float(fill[-1]) if fill else np.nan,
           "im_sigma_core_max": float(sig[:, :, niv: niv + cfg["box"][1]].imag.max()),
           "chi_m_loc": np.load(ldir / "chi_magn_loc.npy")[0, 0, 0, 0].real[:nbos]}
    for name, key in (("magn", "chi_m"), ("dens", "chi_d")):
        c = full_bz(cfg, np.load(ldir / f"chi_phys_q_{name}.npy"))
        out[key] = c.real[:, :, :nbos]
        out[key + "_imag_max"] = float(np.abs(c.imag[:, :, :nbos]).max())
        raw = ldir / f"chi_phys_q_{name}_raw.npy"
        if raw.exists():  # before the lambda correction: the DMFT ladder susceptibility
            out[key + "_dmft"] = full_bz(cfg, np.load(raw)).real[:, :, :nbos]
    lam = ldir / "lambda_sp.txt"
    m = re.findall(r"lambda_magn:\s*([0-9.eE+-]+)", lam.read_text()) if lam.exists() else []
    out["lambda_magn"] = float(m[-1]) if m else np.nan
    out.update(obsfile.derived(out["chi_m"], beta))
    return out


def dmft_convergence(path: Path, n_drift: int = 6) -> dict:
    """Numbers of the DMFT loop, from the iterations of the DMFT file: Im Sigma_imp(i nu_0) per iteration, its spread
    over the last three, the impurity filling, and criterion D1 (amendment A4): the p-value of the least-squares slope
    of Im Sigma_imp(i nu_0) over the last n_drift iterations (t test, n_drift - 2 degrees of freedom; superseded by
    amendment A14's autocorrelation-corrected test, which compare.py and checks/dmft_study.py compute from the iterations
    and the loop's linear-mixing old share recorded here)."""
    from scipy.stats import linregress
    with h5py.File(path, "r") as f:
        attrs = f[".config"].attrs if ".config" in f else {}
        mixing = float(attrs["general.mixing"]) if "general.mixing" in attrs else None
        strategy = attrs["general.mixing_strategy"] if "general.mixing_strategy" in attrs else "linear"  # w2dynamics default
        strategy = strategy.decode() if isinstance(strategy, bytes) else str(strategy)
        its = sorted(k for k in f.keys() if re.fullmatch(r"dmft-\d+", k))
        s0, docc, n = [], [], []
        for k in its:
            siw = f[k]["ineq-001/siw/value"][()].mean(axis=1)[0]
            s0.append(complex(siw[len(siw) // 2]))
            occ = f[k]["ineq-001/occ/value"][()]
            docc.append(float(occ[0, 0, 0, 1]))
            n.append(float(occ[0, 0, 0, 0] + occ[0, 1, 0, 1]))
    im = [x.imag for x in s0]
    d1 = None
    if len(im) >= n_drift:
        fit = linregress(np.arange(n_drift), im[-n_drift:])
        tail = np.array(im[-n_drift:])
        d1 = {"slope_per_iteration": float(fit.slope), "slope_err": float(fit.stderr), "p": float(fit.pvalue),
              "mean": float(tail.mean()), "rel_scatter": float(tail.std(ddof=1) / abs(tail.mean()))}
    return {"n_iterations": len(its), "mixing": mixing, "mixing_strategy": strategy, "im_sigma0_iterations": im, "re_sigma0_last6": [x.real for x in s0[-6:]], "docc_last6": docc[-6:],
            "n_imp_last6": n[-6:], "im_sigma0_change_last": float(abs(s0[-1] - s0[-2])) if len(s0) > 1 else None,
            "im_sigma0_spread_last3": float(max(im[-3:]) - min(im[-3:])) if len(im) >= 3 else None, "D1_drift": d1}


def ladder_input_checks(cfg: dict, siw_r: np.ndarray, giw_r: np.ndarray, n_r: list[float]) -> dict:
    """Criteria D2-D4 (amendment A4) on the 1p worm replicas, the DMFT input of the ladder: replica standard error of
    Im Sigma_imp(i nu_0) relative to its value; Im [G_imp - G_loc[Sigma_imp]] in units of its replica jackknife error at
    the lowest frequencies (G_loc summed on the Lx x Ly grid); the impurity filling."""
    k, nm = siw_r.shape[0], siw_r.shape[1] // 2
    nf = 10
    sig0 = siw_r[:, nm].imag
    mean0 = float(sig0.mean())
    sem0 = float(sig0.std(ddof=1) / np.sqrt(k)) if k > 1 else float("nan")

    def delta(members):
        s, g = siw_r[members].mean(axis=0), giw_r[members].mean(axis=0)
        return (g - gloc(cfg, s))[nm: nm + nf].imag

    d = delta(list(range(k)))
    if k > 1:
        err = L.jackknife_err(np.array([delta(m) for _, m in L.loo_sets(k)[1:]]))
        z = np.abs(d) / np.where(err > 0, err, np.nan)
    else:
        err = z = np.full(nf, np.nan)
    g0 = giw_r.mean(axis=0)[nm: nm + nf].imag
    return {"replicas": k, "im_sigma0": mean0, "im_sigma0_sem": sem0, "D2_rel_error": abs(sem0 / mean0),
            "D3_im_delta_g": d, "D3_im_delta_g_err": err, "D3_z": z, "D3_z_max": float(np.nanmax(z)) if np.isfinite(z).any() else None,
            "D3_rel_max": float(np.abs(d / g0).max()), "D4_n_imp": float(np.mean(n_r))}


def atomic_seed(cfg: dict, work: Path, seed: int) -> Path:
    """A w2dynamics file whose last iteration holds the atomic self-energy U/2 + (U^2/4)/(i nu): one short DMFT
    iteration makes a valid file, then its siw-full is overwritten (load_old reads siw-full, smom-full, mu)."""
    out = work / "seed_atomic.hdf5"
    if out.exists():
        return out
    sdir = work / "dmft_seed"
    shutil.rmtree(sdir, ignore_errors=True)
    sdir.mkdir()
    (sdir / "Parameters.in").write_text(params(cfg, "dmft", seed + 7, 20_000, steps=1))
    L.run_w2dyn_chains([(sdir, "Parameters.in", "w2dyn.log")])
    tmp = work / "seed_atomic.tmp.hdf5"
    shutil.copy(L.latest(sdir, "dmft"), tmp)
    with h5py.File(tmp, "r+") as f:
        d = f["dmft-last/ineq-001/siw-full/value"]  # [orbital, spin, orbital, spin, i nu]
        nw = d.shape[-1] // 2
        vn = (2 * np.arange(-nw, nw) + 1) * np.pi / cfg["beta"]
        a = np.zeros(d.shape, complex)
        a[0, 0, 0, 0] = a[0, 1, 0, 1] = 0.5 * cfg["U"] + 0.25 * cfg["U"] ** 2 / (1j * vn)
        d[...] = a
    tmp.replace(out)
    return out


def _beta_of(run_dir: Path):
    c = run_dir / "config.json"
    return json.loads(c.read_text()).get("beta") if c.exists() else None


def loop_origin(run_dir: Path) -> dict:
    """How the DMFT loop held in run_dir/dmft.hdf5 started: {"start", "start_beta"} (the beta of the run whose loop it
    read, None for a seed start). From run_dir/dmft_origin.json, else from run_dir/config.json (amendment A11)."""
    m = run_dir / "dmft_origin.json"
    if m.exists():
        return json.loads(m.read_text())
    c = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    if c.get("dmft_file"):
        return {**loop_origin(Path(c["dmft_file"]).parent), "dmft_file": c["dmft_file"]}
    if c.get("dmft_readold"):
        return _readold_origin(c["dmft_readold"], c.get("beta"))
    return {"start": c.get("dmft_seed", "unknown"), "start_beta": None}


def _run_of(path: str) -> Path:
    """The run folder of a DMFT file: run/dmft.hdf5, or run/dmft/<file> inside its loop folder."""
    d = Path(path).parent
    return d.parent if d.name == "dmft" and not (d / "config.json").exists() else d


def _readold_origin(readold: str, beta) -> dict:
    """A loop started from another run's loop: start_beta is that run's beta, or, when it ran at this same beta (a loop
    continued), the start_beta of that run's own origin, followed back to where the beta changed."""
    parent = _run_of(readold)
    pb = _beta_of(parent)
    if pb is not None and beta is not None and abs(pb - beta) < 1e-12 and (parent / "config.json").exists():
        up = loop_origin(parent)
        return {**up, "via": [readold] + up.get("via", [])}
    return {"start": "readold " + readold, "start_beta": pb}


def this_origin(cfg: dict) -> dict:
    if cfg["dmft_file"]:
        return {**loop_origin(Path(cfg["dmft_file"]).parent), "dmft_file": cfg["dmft_file"]}
    if cfg["dmft_readold"]:
        return _readold_origin(cfg["dmft_readold"], cfg["beta"])
    return {"start": cfg["dmft_seed"], "start_beta": None}


def run(cfg: dict) -> dict:
    t0 = time.perf_counter()
    work, beta, u = cfg["work"], cfg["beta"], cfg["U"]
    work.mkdir(parents=True, exist_ok=True)
    write_hk(work / "lattice.hk", cfg["Lx"], cfg["Ly"])
    (work / "config.json").write_text(json.dumps({k: v for k, v in cfg.items()}, indent=1, default=str))
    walls = json.loads((work / "walls.json").read_text()) if (work / "walls.json").exists() else {}
    seed0, k = cfg["seed"], cfg["n_replicas"]

    def timed(name: str, fn, cores: int) -> None:
        t_s = time.perf_counter()
        fn()
        walls[name] = walls.get(name, 0.0) + (time.perf_counter() - t_s) * cores  # core-seconds
        (work / "walls.json").write_text(json.dumps(walls))

    # 1. DMFT on the Lx x Ly grid (MPI over the cores of this job), or a copy of another run's converged loop; the
    #    origin of the loop is written next to it (dmft_origin.json) and must match the config on every resume
    ddir = work / "dmft"
    origin_path = work / "dmft_origin.json"
    if (work / "dmft.hdf5").exists():
        if origin_path.exists():
            old = json.loads(origin_path.read_text())
            assert old.get("dmft_file") == cfg["dmft_file"], f"{work}: dmft.hdf5 came from {old}, config says dmft_file {cfg['dmft_file']}"
        else:
            assert not cfg["dmft_file"], f"{work}: dmft.hdf5 exists without a record of its origin; config says dmft_file"
    elif cfg["dmft_file"]:
        shutil.copy(cfg["dmft_file"], work / "dmft.hdf5")
        origin_path.write_text(json.dumps({**this_origin(cfg), "loop_id": f"{time.time():.6f}"}))
    else:
        shutil.rmtree(ddir, ignore_errors=True)
        ddir.mkdir()
        start = cfg["dmft_readold"] or (str(atomic_seed(cfg, work, seed0)) if cfg["dmft_seed"] == "atomic" else None)
        (ddir / "Parameters.in").write_text(params(cfg, "dmft", seed0, cfg["dmft_nmeas"], start=start))
        timed("dmft", lambda: L.run_w2dyn_chains([(ddir, "Parameters.in", "w2dyn.log")], mpi_ranks=L.NCORES), L.NCORES)
        shutil.copy(L.latest(ddir, "dmft"), work / "dmft.hdf5")
        origin_path.write_text(json.dumps({**this_origin(cfg), "loop_id": f"{time.time():.6f}"}))
    origin = loop_origin(work)
    loop_id = origin.get("loop_id", "legacy")  # a new loop (or a new copy) invalidates every stage built on the old one
    if cfg["stop_after"] == "dmft":
        summary = {"config": {kk: (str(v) if isinstance(v, Path) else v) for kk, v in cfg.items()}, "machine": L.MACHINE,
                   "cores": L.NCORES, "core_seconds": walls,
                   "dmft": {**dmft_convergence(work / "dmft.hdf5"), "start": origin["start"], "start_beta": origin["start_beta"]},
                   "finding": None}
        (work / "summary.json").write_text(json.dumps(summary, indent=1, default=L._json_default))
        return summary

    # 2. worm eta calibration (one chain each)
    eta_path = work / "eta.json"
    if not eta_path.exists():
        edir = work / "eta"
        shutil.rmtree(edir, ignore_errors=True)
        edir.mkdir()
        eta0 = {"1p": 0.2, "2p": 0.005}
        (edir / "P1.in").write_text(params(cfg, "1p", seed0 + 11, cfg["eta_pre_n"] * 5, eta0["1p"]))
        (edir / "P2.in").write_text(params(cfg, "2p", seed0 + 12, cfg["eta_pre_n"], eta0["2p"]))
        timed("eta", lambda: L.run_w2dyn_chains([(edir, "P1.in", "w2dyn_1p.log")]), 1)
        timed("eta", lambda: L.run_w2dyn_chains([(edir, "P2.in", "w2dyn_2p.log")]), 1)
        with h5py.File(L.latest(edir, "rep1p"), "r") as f:
            g = f["dmft-last/ineq-001/steps-worm-partition"]
            f1 = [float(g[kk]["value"][()][1:].sum() / g[kk]["value"][()].sum()) for kk in g.keys()]
        f2 = L.read_worm(L.latest(edir, "rep2p"))["worm_fraction"]
        # rule of run_g2_phase2.py: eta = 3 eta_0 (1 - f_max) / f_max, i.e. the largest worm-space fraction becomes 0.75
        fm1, fm2 = max(f1), max(f2.values())
        eta = {"eta0": eta0, "f_1p_at_eta0": f1, "f_2p_at_eta0": f2,
               "1p": 3.0 * eta0["1p"] * (1 - fm1) / fm1, "2p": 3.0 * eta0["2p"] * (1 - fm2) / fm2}
        eta_path.write_text(json.dumps(eta, indent=1))
    eta = json.loads(eta_path.read_text())

    # 3. replicas: independent serial chains, distinct seeds; from the one DMFT file, or (replica_final_nmeas) each from
    #    a DMFT iteration of its own (worm estimator, mixing 0) started from the converged loop
    reps = [work / f"rep{r}" for r in range(k)]
    old_of = {rdir: "../dmft.hdf5" for rdir in reps}
    if cfg["replica_final_nmeas"]:
        jobs = []
        for r, rdir in enumerate(reps):
            fdir = work / f"final{r}"  # one level below work, as every w2dynamics directory (HkFile = ../lattice.hk)
            fdir.mkdir(exist_ok=True)
            if (fdir / "final-done.json").exists():
                if json.loads((fdir / "final-done.json").read_text()).get("loop_id", "legacy") == loop_id:
                    continue
                (fdir / "final-done.json").unlink()
            for stale in fdir.glob("dmft-*.hdf5"):
                stale.unlink()
            (fdir / "Pfinal.in").write_text(params(cfg, "dmft", seed0 + 1000 * (r + 1) + 250, cfg["replica_final_nmeas"],
                                                   eta=eta["1p"], start="../dmft.hdf5", steps=1, mixing=0.0, worm_dmft=True))
            jobs.append((fdir, "Pfinal.in", "w2dyn_final.log"))
        if jobs:
            timed("final", lambda: L.run_w2dyn_chains(jobs), min(len(jobs), L.NCORES))
            for fdir, _, _ in jobs:
                (fdir / "final-done.json").write_text(json.dumps({"file": L.latest(fdir, "dmft").name, "loop_id": loop_id}))
        for r, rdir in enumerate(reps):
            old_of[rdir] = f"../final{r}/" + json.loads((work / f"final{r}" / "final-done.json").read_text())["file"]
    for stage, nmeas, prefix in (("1p", cfg["n1p"], "rep1p"), ("2p", cfg["n2p"], "rep2p")):
        if stage == "2p" and cfg["stop_after"] == "1p":
            break
        jobs = []
        for r, rdir in enumerate(reps):
            rdir.mkdir(exist_ok=True)
            marker = rdir / f"{stage}-done.json"
            if marker.exists():  # done from the same input (markers without one predate A8: the shared loop file)
                mk = json.loads(marker.read_text())
                if mk.get("old", "../dmft.hdf5") == old_of[rdir] and mk.get("loop_id", "legacy") == loop_id:
                    continue
                marker.unlink()
            for stale in rdir.glob(f"{prefix}-*.hdf5"):
                stale.unlink()
            seed = seed0 + 1000 * (r + 1) + (500 if stage == "2p" else 0)
            (rdir / f"P{stage}.in").write_text(params(cfg, stage, seed, nmeas, eta[stage], old=old_of[rdir]))
            jobs.append((rdir, f"P{stage}.in", f"w2dyn_{stage}.log"))
        if jobs:
            timed(stage, lambda: L.run_w2dyn_chains(jobs), min(len(jobs), L.NCORES))
            for rdir, _, _ in jobs:
                (rdir / f"{stage}-done.json").write_text(json.dumps({"file": L.latest(rdir, prefix).name, "old": old_of[rdir],
                                                                     "loop_id": loop_id}))

    # 4. replica data
    siw_r, giw_r, docc_r, n_r, worms, g2s, g4_sum = [], [], [], [], [], [], None
    for rdir in reps:
        with h5py.File(L.latest(rdir, "rep1p"), "r") as f:
            grp = f["dmft-last/ineq-001"]
            siw_r.append(grp["siw/value"][()].mean(axis=1)[0])
            giw_r.append(grp["giw/value"][()].mean(axis=1)[0])
            docc_r.append(float(grp["occ/value"][0, 0, 0, 1]))
            occ = grp["occ/value"][()]
            n_r.append(float(occ[0, 0, 0, 0] + occ[0, 1, 0, 1]))
        if cfg["stop_after"] == "1p":
            continue
        w = L.read_worm(L.latest(rdir, "rep2p"))
        worms.append({kk: w[kk] for kk in ("worm_fraction", "eta", "sign")})
        g2s.append(L.dens_magn(w["g4"]))
        g4_sum = {n: a.copy() for n, a in w["g4"].items()} if g4_sum is None else {n: g4_sum[n] + a for n, a in w["g4"].items()}
    siw_r, giw_r = np.array(siw_r), np.array(giw_r)
    nm, ncut = siw_r.shape[1] // 2, n_cut(cfg)
    if cfg["stop_after"] == "1p":
        summary = {"config": {kk: (str(v) if isinstance(v, Path) else v) for kk, v in cfg.items()}, "machine": L.MACHINE,
                   "cores": L.NCORES, "core_seconds": walls,
                   "dmft": {**dmft_convergence(work / "dmft.hdf5"), "start": origin["start"], "start_beta": origin["start_beta"]},
                   "replica_inputs": [old_of[rd] for rd in reps],
                   "ladder_input": ladder_input_checks(cfg, siw_r, giw_r, n_r), "eta": eta,
                   "d_imp_1p_stage": [float(np.mean(docc_r)), float(np.std(docc_r, ddof=1) / np.sqrt(k)) if k > 1 else None],
                   "im_sigma_1p_0_5": siw_r.mean(axis=0).imag[nm: nm + 6],
                   "re_sigma_1p_minus_half_u_0_5": siw_r.mean(axis=0).real[nm: nm + 6] - 0.5 * u, "finding": None}
        (work / "summary.json").write_text(json.dumps(summary, indent=1, default=L._json_default))
        return summary
    g4_all = {n: a / k for n, a in g4_sum.items()}

    # 5. DGAmore on the all-replica mean and on every leave-one-out mean
    def make_inputs(d: Path, members: list[int]) -> None:
        d.mkdir(exist_ok=True)
        sig = tail_sigma(cfg, siw_r[members].mean(axis=0))
        write_1p(d / "1p.hdf5", cfg, sig, gloc(cfg, sig))
        L.write_g4iw_sym(d / "g4iw_sym.hdf5", {1: (np.mean([g2s[j][0] for j in members], axis=0),
                                                  np.mean([g2s[j][1] for j in members], axis=0))})

    obs, finding = [], None
    built_from = {"1p": [L.latest(rd, "rep1p").name for rd in reps], "2p": [L.latest(rd, "rep2p").name for rd in reps],
                  "box": list(cfg["box"]), "loop_id": loop_id}
    for label, members in L.loo_sets(k):
        d = work / f"jk_{label}"
        res_path = d / "obs.npz"
        if res_path.exists() and ((d / "built_from.json").read_text() if (d / "built_from.json").exists() else None) != json.dumps(built_from):
            res_path.unlink()  # built from other replica files (or of unknown origin): redone
        if not res_path.exists():
            make_inputs(d, members)
            dga_config(cfg, d / "dga", d)
            t_s = time.perf_counter()
            try:
                ldir = L.run_dga(d / "dga", n_ranks=L.NCORES, save_raw_chi=True)
            except Exception as exc:
                tail = (d / "dga" / "dgamore.log").read_text()[-4000:]
                finding = {"stage": f"DGAmore ({label})", "error": repr(exc), "log_tail": tail,
                           "lambda_error": [p.read_text() for p in (d / "dga").rglob("lambda_error_*.txt")]}
                (work / "finding.json").write_text(json.dumps(finding, indent=1))
                break
            finally:
                (d / "g4iw_sym.hdf5").unlink(missing_ok=True)
            stats = json.loads((d / "dga" / "run_stats.json").read_text())
            walls["dga"] = walls.get("dga", 0.0) + (time.perf_counter() - t_s) * L.NCORES
            walls["dga_one_run_wall_s"], walls["dga_peak_rss_GB"] = stats["wall_s"], stats["peak_rss_sum_GB"]
            (work / "walls.json").write_text(json.dumps(walls))
            np.savez(res_path, **dga_observables(cfg, ldir, d / "dga" / "dgamore.log"))
            (d / "built_from.json").write_text(json.dumps(built_from))
        obs.append(dict(np.load(res_path)))

    dmft_info = dmft_convergence(work / "dmft.hdf5")
    dmft_info["ladder_input"] = ladder_input_checks(cfg, siw_r, giw_r, n_r)
    sig_mean = siw_r.mean(axis=0)
    # self-consistency of the self-energy that enters the ladder: the impurity G of the worm (1p) stage against the
    # grid's G_loc[Sigma of that stage], at the ten lowest frequencies
    g_imp, g_lat = giw_r.mean(axis=0), gloc(cfg, sig_mean)
    dmft_info.update({
        "start": origin["start"], "start_beta": origin["start_beta"], "replica_inputs": [old_of[rd] for rd in reps],
        "gimp_vs_gloc_max_rel_10": float(np.abs(g_imp[nm: nm + 10] / g_lat[nm: nm + 10] - 1.0).max()),
        "re_sigma_minus_half_u_0_5": (sig_mean.real[nm: nm + 6] - 0.5 * u), "ph_symmetrized": bool(cfg["ph_symmetrize"]),
        "d_imp_1p_stage": float(np.mean(docc_r))})
    im_pos = sig_mean.imag[nm: nm + ncut]
    summary = {
        "config": {kk: (str(v) if isinstance(v, Path) else v) for kk, v in cfg.items()},
        "machine": L.MACHINE, "cores": L.NCORES, "core_seconds": walls, "wall_s_this_invocation": time.perf_counter() - t0,
        "dmft": dmft_info, "eta": eta, "worm_records_per_replica": worms,
        "d_dmft_impurity": [float(np.mean(docc_r)), float(np.std(docc_r, ddof=1) / np.sqrt(k)) if k > 1 else None],
        "dmft_im_sigma_0_5": sig_mean.imag[nm: nm + 6], "dmft_sigma_causal_below_n_cut": bool((im_pos < 0).all()),
        "dmft_im_sigma_0_5_sem": (siw_r.imag.std(axis=0, ddof=1) / np.sqrt(k))[nm: nm + 6] if k > 1 else None,
        "dmft_im_sigma_at_n_cut_minus_1": [float(im_pos[-1]), float(-0.25 * u**2 / ((2 * ncut - 1) * np.pi / beta))],
        "spin_flip_partner_rel_frobenius": L.partner_mismatch(g4_all, n_v=5, m_w=2),
        "finding": finding,
    }
    if finding is None:
        full = obs[0]
        jk = (lambda key: L.jackknife_err(np.array([o[key] for o in obs[1:]]))) if k > 1 else (lambda key: np.full(np.shape(full[key]), np.nan))
        sig_err = L.jackknife_err(np.array([o["sigma"].real for o in obs[1:]])) + 1j * L.jackknife_err(np.array([o["sigma"].imag for o in obs[1:]])) if k > 1 else np.full(full["sigma"].shape, np.nan + 0j)
        box_err = L.jackknife_err(np.array([o["sigma_box"].imag for o in obs[1:]])) if k > 1 else np.full(full["sigma_box"].shape, np.nan)
        data = {"chi_m": full["chi_m"], "chi_m_err": jk("chi_m"), "chi_d": full["chi_d"], "chi_d_err": jk("chi_d"),
                "sigma_box": full["sigma_box"], "sigma_box_err_im": box_err, "g_half": full["g_half"], "g_half_err": jk("g_half"),
                "sigma": full["sigma"], "sigma_err_re": sig_err.real, "sigma_err_im": sig_err.imag, "g": full["g"],
                "docc": float(full["docc"]), "docc_err": float(jk("docc")), "density": float(full["density"]), "density_err": float(jk("density")),
                "r": full["r"], "r_err": jk("r"), "e_pole": full["e_pole"], "e_pole_err": jk("e_pole"),
                "chi_m_loc": full["chi_m_loc"], "chi_m_loc_err": jk("chi_m_loc")}
        if "chi_m_dmft" in full:
            data.update({"chi_m_dmft": full["chi_m_dmft"], "chi_m_dmft_err": jk("chi_m_dmft")})
        causal = float(np.max(full["sigma"].imag))
        summary.update({
            "lambda_magn": float(full["lambda_magn"]), "lambda_magn_err": float(jk("lambda_magn")),
            "mu_dga": float(full["mu_dga"]), "n_dga": float(full["density"]),
            "max_im_sigma_first_nfer": causal, "max_im_sigma_core": float(full["im_sigma_core_max"]),
            "sigma_causal": bool(full["im_sigma_core_max"] <= 0), "chi_m_min": float(full["chi_m"].min()),
            "chi_m_positive": bool(full["chi_m"].min() > 0), "chi_m_imag_max": float(full["chi_m_imag_max"]),
            "chi_m_dmft_min_static": float(full["chi_m_dmft"][:, :, 0].min()) if "chi_m_dmft" in full else None,
            "g_half_truncation": float(full["g_half_truncation"]), "n_sigma_frequencies": int(full["sigma_box"].shape[-1]),
            "error_is": "jackknife over replicas only; box and shell differences are added by obsfile.py combine",
        })
        info = {kk: v for kk, v in summary.items() if kk not in ("worm_records_per_replica",)}
        info["code"] = "ladder_run.py (w2dynamics + DGAmore, lambda 'sp')"
        obsfile.write_obs(cfg["out"], method="ladder", lx=cfg["Lx"], ly=cfg["Ly"], u=u, beta=beta, data=data, info=info)
    (work / "summary.json").write_text(json.dumps(summary, indent=1, default=L._json_default))
    return summary


if __name__ == "__main__":
    s = run(load_config(Path(sys.argv[1])))
    keep = ("lambda_magn", "lambda_magn_err", "mu_dga", "n_dga", "sigma_causal", "max_im_sigma_core", "chi_m_positive",
            "chi_m_min", "chi_m_dmft_min_static", "d_dmft_impurity", "dmft", "core_seconds", "finding")
    print(json.dumps({kk: s.get(kk) for kk in keep}, indent=1, default=L._json_default))
    sys.exit(0 if s["finding"] is None else 3)
