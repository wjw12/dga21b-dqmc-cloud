"""Finite-cluster positive-energy contributions to chi(q,0), with elastic weight."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from thermal_ed import ThermalED
from obsfile import read_obs

root=Path(sys.argv[1])
ed=ThermalED(4,2,9.9,cache=root/'ed_cache')
beta=9.64
ref=read_obs(root/'ed_4x2_b9p64/obs_ed.h5')
weights,pop,dropped=ed.weights(beta,1e-14)
for ix,iy in [(2,0),(0,1)]:
    by_energy={}
    phase=(-1.)**(ed.sites[:,0] if ix else ed.sites[:,1])
    for sector,p in pop.items():
        if not len(p): continue
        v=ed.vec[sector]
        op=(ed.diag_op(sector,phase,'u')-ed.diag_op(sector,phase,'d'))/2
        overlap=(v.T@(op[:,None]*v[:,p]))**2
        e=ed.ev[sector]
        for col,a in enumerate(p):
            gap=e-e[a]
            elastic=abs(gap)<1e-9
            w=weights[sector][a]
            by_energy[0.]=by_energy.get(0.,0.)+beta*w*overlap[elastic,col].sum()
            mask=(gap>1e-9)&(overlap[:,col]>1e-18)
            strength=2*w*(-np.expm1(-beta*gap[mask]))*overlap[mask,col]/gap[mask]
            for key,val in zip(gap[mask].round(7),strength):
                by_energy[key]=by_energy.get(key,0.)+val
    total=sum(by_energy.values())
    np.testing.assert_allclose(total*2/8,ref['chi_m'][ix,iy,0],rtol=1e-8)
    print((ix,iy),'static response weight by energy, strongest first',[(float(k),round(v/total,5)) for k,v in sorted(by_energy.items(),key=lambda kv:-kv[1])[:5]],'E_m',ref['e_pole'][:,ix,iy])
