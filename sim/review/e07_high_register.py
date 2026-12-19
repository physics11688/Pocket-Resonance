"""Expanded high-register grid; same 1D lip model and DC correction for all."""
import json, multiprocessing as mp
import numpy as np
import e05_broadband as B
import resistance_lip_check as L
HERE=B.HERE
def main():
    L.prepare()
    d=json.loads((HERE/'e05_broadband_results.json').read_text())
    p=next(a['main'] for a in d['results'] if a['weight']==.4)
    f=np.fft.rfftfreq(L.L.NFFT,1/L.L.FS);f[0]=.5;m=B.E.Model(f,n=140)
    z,_=m.eval(B.X,'E2',main=B.matrix(m,p),side_radius_mm=16.)
    assert np.all(z.real>0)
    L.Z['E2B-0.4']=np.fft.irfft(z,L.L.NFFT)[:L.L.NFFT//2]
    L.pt['E2B-0.4']=np.array([B.dc(p,q)+L.R.mp(q) for q in L.qtab])
    # Expanded symmetric domain of the previous ratios, no cherry-picking.
    jobs=[(n,i,r,p,True) for n in L.Z for i in (7,8) for r in (.60,.62,.65,.67,.70,.72,.75,.77,.80,.82,.86) for p in (1500.,3000.,6000.)]
    with mp.get_context('fork').Pool(4) as pool:rows=list(pool.imap(L.job,jobs,chunksize=4))
    summary={}
    for n in L.Z:
        sel=[r for r in rows if r['name']==n and r['valid']]
        summary[n]=[dict(partial=i,valid=sum(r['partial']==i for r in sel),success=sum(r['ok'] and r['partial']==i for r in sel),lowest_tested_success_Pa=min((r['mouth_pressure_Pa'] for r in sel if r['ok'] and r['partial']==i),default=None)) for i in (7,8)]
    (HERE/'e07_high_register.json').write_text(json.dumps(dict(status='1D only, expanded high-register grid',summary=summary,rows=rows),indent=1)+'\n')
    print(summary,flush=True)
if __name__=='__main__':main()
