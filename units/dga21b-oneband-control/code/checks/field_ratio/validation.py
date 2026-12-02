"""Final read of VALIDATION.md. Run with the campaign's paired/ directory."""
import csv
import json
import sys
import tomllib
from pathlib import Path

import h5py
import numpy as np
from field import spin_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from dqmc_post import fourier_spline
from obsfile import read_obs

beta = 9.64
omega = np.array([0., 6*np.pi/beta])
phase = (-1.)**(np.arange(8)%4)
unit = Path(__file__).resolve().parents[3]


def load_walker(root, walker):
    d = root/f'w-{walker}'
    p = tomllib.loads((d/'params.toml').read_text())
    status = tomllib.loads((d/'status.toml').read_text())
    expected = dict(beta=beta, U=9.9, Lx=4, Ly=2, L_tau=256, binsize=2500,
                    seed=760100+1000*walker, ntherm=2000, nupdates=1, save_spin_field=True,
                    start='hot' if walker%2 else 'neel')
    assert all(p[k] == value for k,value in expected.items()), (walker,p)
    assert status['complete'] and status['bins_done'] == 404 and status['dG_last'] <= 1e-5
    fields = np.memmap(d/'fields.i8',dtype='i1',mode='r').reshape(404,2500,256,8)
    bins = []
    for b in range(4,404):
        samples = fields[b]
        assert np.all(abs(samples)==1)
        curve = spin_curve(samples,phase,beta,9.9).mean(axis=0)
        with h5py.File(d/f'bins/pID-0/bin-{b+1}.h5') as f:
            assert abs(f['GLOBAL/sgn'][()]-1) < 1e-12
            c = f['CORRELATIONS/STANDARD/TIME-DISPLACED/spin_z/POSITION'][0].real
            wick = c.reshape(257,8)@phase
        bins.append(2*fourier_spline(np.stack((curve,wick)),beta,omega).real)
    return bins


def metrics(pair):
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = pair[...,1]/pair[...,0]
        energy = omega[1]*np.sqrt(ratio/(1-ratio))
    return np.concatenate((pair,ratio[...,None],energy[...,None]),axis=-1)


def jackknife(sums):
    return metrics((sums.sum(axis=0)-sums)/(len(sums)-1))


def error(replicas):
    return np.sqrt((len(replicas)-1)*np.mean((replicas-replicas.mean(axis=0))**2,axis=0))


def read(root):
    bins=np.asarray([load_walker(root,w) for w in range(1,7)])
    walkers=bins.mean(axis=1)
    estimate=metrics(walkers.mean(axis=0))
    standard=read_obs(root/'obs.h5')
    np.testing.assert_allclose(estimate[1,:2],standard['chi_m'][2,0,[0,3]],rtol=1e-8,atol=1e-12)
    wloo=jackknife(walkers)
    se=error(wloo)
    bloo=jackknife(bins.reshape(-1,2,2))
    square=(bloo-bloo.mean(axis=0))**2
    with np.errstate(invalid='ignore',divide='ignore'):
        shares=square.max(axis=0)/square.sum(axis=0)
    shifts=np.max(abs(bloo-estimate),axis=0)/abs(estimate)
    refs={row[1]:np.array(row[2:],float) for line in (unit/'results/a15-exact-transfer.txt').read_text().splitlines()
          if (row:=line.split())[0]=='256'}
    result={}
    for i,(label,insertion) in enumerate([('field','interaction'),('Wick','kinetic')]):
        exact=refs[insertion]
        diff=abs(estimate[i,3]-exact[3])
        limit=.01*exact[3]
        stable=shifts[i,3]<.01 and np.all(shares[i,2:]<.5)
        ratios=np.r_[estimate[i,2],wloo[:,i,2],bloo[:,i,2]]
        valid=(np.all((ratios>0)&(ratios<1)) and
               all(np.isfinite(x).all() for x in (wloo[:,i],bloo[:,i],estimate[i],shares[i,2:])))
        verdict='protocol_failed'
        if valid and stable:
            if diff<=limit and diff<=3*se[i,3] and se[i,3]<=limit:
                verdict='pass'
            elif diff>limit and diff>3*se[i,3]:
                verdict='resolved_discrepancy'
        result[label]=dict(verdict=verdict,values=estimate[i].tolist(),reference=exact.tolist(),
                           walker_se=se[i].tolist(),maximum_bin_shifts=shifts[i].tolist(),
                           maximum_variance_shares=shares[i].tolist(),
                           hot=metrics(walkers[::2,i].mean(axis=0)).tolist(),
                           neel=metrics(walkers[1::2,i].mean(axis=0)).tolist())
    detail=root/'bin_influences.csv.tmp'
    with detail.open('w',newline='') as f:
        out=csv.writer(f)
        out.writerow(['walker','bin','estimator','quantity','deleted_value','fractional_shift','variance_share'])
        normalization=square.sum(axis=0)
        for k,deleted in enumerate(bloo):
            for i,label in enumerate(['field','Wick']):
                for j,key in enumerate(['chi0','chi3','r3','E3']):
                    out.writerow([k//400+1,k%400+5,label,key,deleted[i,j],
                                  (deleted[i,j]-estimate[i,j])/estimate[i,j],
                                  square[k,i,j]/normalization[i,j] if normalization[i,j]>0 else None])
    detail.replace(root/'bin_influences.csv')
    result['paired_field_minus_Wick']=(estimate[0]-estimate[1]).tolist()
    result['paired_se']=error(wloo[:,0]-wloo[:,1]).tolist()
    result['columns']=['chi0','chi3','r3','E3']
    return result


if __name__=='__main__':
    root=Path(sys.argv[1])
    try:
        result=read(root)
    except (AssertionError, ValueError, OSError, KeyError) as exc:
        result=dict(verdict='protocol_failed',input_error=repr(exc))
    temp=root/'validation.json.tmp'
    temp.write_text(json.dumps(result,indent=2)+'\n')
    temp.replace(root/'validation.json')
    print(json.dumps(result))
