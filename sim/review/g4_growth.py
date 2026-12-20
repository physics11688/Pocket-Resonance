"""G4 attack proxy. Track last sustained rise of cup AC, no player calibration."""
import json
from multiprocessing import get_context
import numpy as np
import attack_ramps as A

def test(job):
    name,r,pm,ms=job
    res=A.simulate(name,349.5*r,pm,ramp=ms/1000)
    if res is None or res[2]>.0005:return ['invalid']
    p,u,_=res
    a=A.ST.analyze(p,pm,349.5)
    if a['classification']!='target':return [a['classification'],a.get('hz',a.get('f_Hz'))]
    env=p.reshape(-1,441).std(axis=1)
    def rise(frac):
        below=np.flatnonzero(env<frac*a['ac_rms_Pa'])
        return int(below[-1]+1) if len(below) else 0
    i,j=rise(.1),rise(.8)
    if i<3 or j>52:return ['unresolved']
    def flow(k):return float(1000*u[441*k:441*(k+3)].mean())
    return ['target',a['f_Hz'],10*i,10*(j-i),flow(i-3),flow(j),a['ac_rms_Pa']]

if __name__=='__main__':
    names=A.P.prepare(['c08_try_a2.json','c08_try_g4.json'])
    keys=[(r/100,pm,ms) for r in range(70,85) for pm in (1500,2000,2500,3000) for ms in (10,20,40)]
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(test,[(n,*k) for k in keys for n in names],chunksize=2)
    print(json.dumps(dict(names=names,fields=['status','Hz','t10_ms','rise10_80_ms','pre_Lps','post_Lps','tail_Pa'],
        cases=[[*k,*rows[3*i:3*i+3]] for i,k in enumerate(keys)]),allow_nan=False))
