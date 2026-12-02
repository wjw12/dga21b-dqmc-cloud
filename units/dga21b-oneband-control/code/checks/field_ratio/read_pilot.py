"""Read the matched 4x2 pilot. Uncertainty uses independent walker means."""
from pathlib import Path
import sys
import h5py
import numpy as np
from field import spin_curve
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dqmc_post import fourier_spline

beta,u,slices=9.64,9.9,256
phase=(-1.)**(np.arange(8)%4)
omega=np.array([0.,6*np.pi/beta])
means=[]
all_bins=[]
for w in range(1,5):
    root=Path(sys.argv[1])/f'w-{w}'
    fields=np.memmap(root/'fields.i8',dtype='i1',mode='r').reshape(80,100,slices,8)
    assert fields.shape[0]==80
    vals=[]
    for b,h in enumerate(fields,1):
        assert np.all(abs(h)==1)
        field=spin_curve(h,phase,beta,u).mean(axis=0)
        with h5py.File(root/f'bins/pID-0/bin-{b}.h5') as f:
            assert abs(f['GLOBAL/sgn'][()]-1)<1e-12
            c=f['CORRELATIONS/STANDARD/TIME-DISPLACED/spin_z/POSITION'][0].real
            wick=(c.reshape(slices+1,8)@phase)
        vals.append(2*fourier_spline(np.stack((field,wick)),beta,omega).real)
    means.append(np.mean(vals,axis=0))
    all_bins.extend(vals)
means=np.array(means)
def metrics(x):
    r=x[...,1]/x[...,0]
    return np.concatenate((x,r[...,None],(omega[1]*np.sqrt(r/(1-r)))[...,None]),axis=-1)
central=metrics(means.mean(axis=0))
loo=np.stack([metrics(np.delete(means,w,axis=0).mean(axis=0)) for w in range(4)])
def se(x): return np.sqrt(3/4*np.sum((x-x.mean(axis=0))**2,axis=0))
print('columns chi0 chi3 r3 E3; independent walkers = 4')
for label,v in zip(['field','Wick'],range(2)): print(label,central[v],'+-',se(loo)[v])
print('paired difference',central[0]-central[1],'+-',se(loo[:,0]-loo[:,1]))
print('per walker means (field chi0 chi3; Wick chi0 chi3)', means.tolist())

blocks=np.asarray(all_bins)
bin_loo=metrics((blocks.sum(axis=0)-blocks)/(len(blocks)-1))
delta=bin_loo-bin_loo.mean(axis=0)
print('largest share of delete-one-bin squared deviations (100 sweeps/bin)')
print(np.max(delta**2,axis=0)/np.sum(delta**2,axis=0))
