"""Compare 1D DC-aware lip screening for E2R broadband refinements."""
import json,multiprocessing as mp
import numpy as np
import e05_broadband as B
import resistance_lip_check as L
HERE=B.HERE
d=json.loads((HERE/'e05_broadband_results.json').read_text())
ff=np.fft.rfftfreq(L.L.NFFT,1/L.L.FS);ff[0]=.5
m=B.E.Model(ff,n=140)
data=json.loads((HERE/'e04_validation.json').read_text())
summary=dict(data['lip_summary'])
for a in d['results']:
    n=f"E2B-{a['weight']}";p=a['main']
    z,_=m.eval(B.X,'E2',main=B.matrix(m,p),side_radius_mm=16.)
    assert np.all(np.isfinite(z)) and np.all(z.real>0)
    L.Z[n]=np.fft.irfft(z,L.L.NFFT)[:L.L.NFFT//2]
    L.pt[n]=np.array([B.dc(p,q)+L.R.mp(q) for q in L.qtab])
jobs=[(n,i,r,q,True) for n in L.Z for i in range(2,9) for r in (.67,.72,.77) for q in (750.,1500.,3000.,6000.)]
with mp.get_context('fork').Pool(4) as pool:rows=list(pool.imap(L.job,jobs,chunksize=4))
for n in L.Z:
    sel=[r for r in rows if r['name']==n and r['valid']]
    summary[n]=dict(valid=len(sel),success=sum(r['ok'] for r in sel),partials=[dict(partial=i,valid=sum(r['partial']==i for r in sel),success=sum(r['ok'] and r['partial']==i for r in sel),lowest_tested_success_Pa=min((r['mouth_pressure_Pa'] for r in sel if r['ok'] and r['partial']==i),default=None)) for i in range(2,9)])
(HERE/'e06_broadband_lips.json').write_text(json.dumps(dict(status='1D + DC approximation only',summary=summary,rows=rows),indent=1)+'\n')
for n,a in summary.items():print(n,a['success'],a['valid'],[a['success'] for a in a['partials']],flush=True)
