"""Compare saved A15 data with the deterministic finite-step transfer trace."""
import csv
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from dqmc_post import fit_dtau2
table=list(csv.DictReader(Path(sys.argv[1]).open()))
lines=[s.split() for s in Path(sys.argv[2]).read_text().splitlines()]
for col,gate,idx in [(2,'G1','0'),(3,'G1','3'),(5,'G2','3')]:
    rows = [r for r in table if r['gate'].startswith(gate) and r['qx_index']=='2'
            and r['qy_index']=='0' and r['frequency_index']==idx]
    exact=np.array([float(next(v[col] for v in lines if v[:2]==[r['L_tau'],'kinetic'])) for r in rows])
    val,err,dt,ed=(np.array([float(r[k]) for r in rows]) for k in ('value','error','dtau','ed'))
    intercept,*_=fit_dtau2(dt**2, exact, err)
    print(gate,idx,'steps',[r['L_tau'] for r in rows],'residuals in SE',(val-exact)/err,
          'exact-fit percent error',100*(intercept/ed[0]-1),
          'actual extrapolation percent error',100*(float(rows[0]['extrapolated'])/ed[0]-1))
