"""Sum all 256 Hirsch histories of a two-site, four-slice grand canonical dimer."""
import itertools
import numpy as np
from scipy.linalg import expm
from field import spin_curve

beta, u, slices = 1.6, 4., 4
dt = beta/slices
eye = np.eye(4)
hop = np.zeros((4,4))
hop[1,2] = hop[2,1] = -1
kin = expm(-dt*(np.kron(hop,eye)+np.kron(eye,hop)))
occ = np.array([[(i>>s)&1 for s in range(2)] for i in range(4)])
spin = (occ[:,None,:]-occ[None,:,:]).reshape(16,2)
lam = np.arccosh(np.exp(u*dt/2))
hist = np.array(list(itertools.product([-1.,1.],repeat=8))).reshape(-1,slices,2)
weights = []
for h in hist:
    prod = np.eye(16)
    for s in h:
        prod = prod @ (np.exp(lam*(spin@s))[:,None]*kin)
    weights.append(np.trace(prod))
transfer = (np.cosh(lam*spin).prod(axis=1))[:,None]*kin
for phase in (np.ones(2),np.array([1.,-1.])):
    curve = np.average(spin_curve(hist,phase,beta,u),axis=0,weights=weights)
    op = np.diag(spin@phase/2)
    power = lambda n: np.linalg.matrix_power(transfer,n)
    ref = [np.trace(op@power(k)@op@power(slices-k))/(2*np.trace(power(slices))) for k in range(slices+1)]
    np.testing.assert_allclose(curve,ref,atol=1e-13,rtol=0)
    print('phase',phase,'max difference',max(abs(curve-ref)))
