"""A15 doubled data. Run on bunny with the V1 root as the argument."""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import dqmc_post
import obsfile

root = Path(sys.argv[1])
beta = 9.64
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow(["Ltau", "qx_index", "qy_index", "quantity", "mean", "jackknife_se",
                 "largest_shift_pct", "largest_variance_share", "walker", "bin"])
for slices in (192, 256, 384):
    run = root / f"v1_4x2_b9p64_lt{slices}"
    saved = obsfile.read_obs(run / "obs.h5")
    assert saved["info"]["bins_per_walker_used"] == [396] * 6
    for ix, iy in [(2, 0), (0, 1)]:
        # At these self-inverse momenta the point-group average is the identity.
        phase = (-1.) ** (np.arange(4)[None, :] if ix else np.arange(2)[:, None])
        curves = []
        for walker in range(1, 7):
            for b in range(5, 401):
                with h5py.File(run / f"w-{walker}/bins/pID-0/bin-{b}.h5") as f:
                    assert abs(f["GLOBAL/sgn"][()] - 1) < 1e-12
                    c = f["CORRELATIONS/STANDARD/TIME-DISPLACED/spin_z/POSITION"][0].real
                    curves.append(np.sum(c * phase, axis=(1, 2)))
        curves = np.asarray(curves)
        omegas = np.array([0., 6*np.pi/beta])
        blocks = np.concatenate([2*dqmc_post.fourier_spline((a+a[:, ::-1])/2, beta, omegas).real
                                 for a in np.array_split(curves, 32)])
        n = len(blocks)
        def quantities(pair):
            c0, c3 = pair.T
            ratio = c3 / c0
            return np.stack((c0, c3, ratio, omegas[1]*np.sqrt(ratio/(1-ratio))), axis=-1)
        full = quantities(blocks.mean(axis=0))
        deleted = quantities((blocks.sum(axis=0) - blocks)/(n-1))
        deviation = deleted - deleted.mean(axis=0)
        variance = (deviation**2).sum(axis=0)
        se = np.sqrt(variance*(n-1)/n)
        for j, (key, index) in enumerate([("chi_m",(ix,iy,0)),("chi_m",(ix,iy,3)),
                                          ("r",(2,ix,iy)),("e_pole",(2,ix,iy))]):
            np.testing.assert_allclose([full[j], se[j]], [saved[key][index], saved[key+"_err"][index]], rtol=1e-7)
            k = np.argmax(deviation[:,j]**2)
            output.writerow([slices,ix,iy,["chi0","chi3","r3","E3"][j],full[j],se[j],
                             100*max(abs(deleted[:,j]-full[j]))/abs(full[j]),
                             deviation[k,j]**2/variance[j],k//396+1,k%396+5])
