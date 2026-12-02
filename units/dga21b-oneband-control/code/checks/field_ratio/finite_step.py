"""Exact finite-step 4x2 spin susceptibility at the potential and kinetic layers."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from thermal_ed import torus, Species
from dqmc_post import fourier_spline

def calculate(slices):
    sites,h,_,_=torus(4,2,1.)
    n=len(sites)
    beta,u=9.64,9.9
    dt=beta/slices
    tau=np.linspace(0,beta,slices+1)
    curves=np.zeros((2,slices+1))
    partition=0.
    species=[Species(n,j,h) for j in range(n+1)]
    kinetic=[expm(-dt*sp.hop/2) for sp in species]
    phase=(-1.)**sites[:,0]
    for up in range(n+1):
        for dn in range(up+1):
            su,sd=species[up],species[dn]
            # Centering at half filling includes all grand canonical sectors.
            pot=u*((su.occ-.5)@(sd.occ-.5).T).ravel()
            a=np.kron(kinetic[up],kinetic[dn])*np.exp(-dt*pot/2)[None,:]
            eig,v=np.linalg.eigh(a.T@a)
            assert np.all(eig>0)
            energy=-np.log(eig)/dt
            weight=eig**slices
            mult=1 if up==dn else 2
            partition+=mult*weight.sum()
            # Unnormalized cutoff relative to a rigorous lower bound on Z:
            # Jensen on a half-filled localized state gives Z >= exp(beta*U*N/4)
            # for the interaction-layer transfer (diagonal kinetic element >= 1).
            selected=np.flatnonzero(weight>1e-16*np.exp(beta*u*n/4))
            if not len(selected): continue
            op=(np.repeat(su.occ@phase,sd.dim)-np.tile(sd.occ@phase,su.dim))/2
            vi=v[:,selected]
            vk=(a@vi)/np.sqrt(eig[selected])
            amplitudes=[v.T@(op[:,None]*vi),
                        (v.T@(a.T@(op[:,None]*vk)))/np.sqrt(eig[:,None])]
            for col,idx in enumerate(selected):
                gap=energy-energy[idx]
                equal=abs(gap)<1e-9
                positive=gap>1e-9
                for j,amp in enumerate(amplitudes):
                    strength=amp[:,col]**2
                    curves[j]+=mult*weight[idx]*strength[equal].sum()
                    keep=positive & (strength>1e-20)
                    decay=np.exp(-tau[:,None]*gap[keep])
                    curves[j]+=mult*weight[idx]*((decay+decay[::-1])@strength[keep])
    chi=2*fourier_spline(curves/(n*partition),beta,np.array([0.,6*np.pi/beta])).real
    for label,(c0,c3) in zip(['interaction','kinetic'],chi):
        r=c3/c0
        print(slices,label,c0,c3,r,6*np.pi/beta*np.sqrt(r/(1-r)),flush=True)

if __name__=='__main__':
    for value in sys.argv[1:]: calculate(int(value))
