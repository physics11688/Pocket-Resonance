"""Reuse R33 equations with variable mouth pressure ramp only."""
import inspect
import r38 as t
import r33
import numpy as np
import json
from multiprocessing import get_context

def trial(job):
    name,s,ms=job
    source=inspect.getsource(r33.play)
    assert source.count('ramp=.02')==1
    scope=vars(r33).copy()
    exec(source.replace('ramp=.02',f'ramp={ms/1000}'),scope)
    f,m,h=t.par[0]
    wave=scope['play'](name,f,s*233,dict(mu300=m*f/300,h0=h,b=.012,Ql=20),[],17640)
    rms,c=t.track(wave,233)
    assert np.isfinite(wave).all()
    def stable(th):
        n=int(np.cumprod(((rms>=th)&(abs(c)<=30))[::-1]).sum())
        return 20+10*(len(c)-n) if n>=30 else None
    return [stable(100),stable(.5*np.median(rms[-30:]))]

if __name__=='__main__':
    t.par=t.settings(20)
    jobs=[]
    for n in ('trumpet','F','D'):
        if n=='trumpet':t.L.impulse(n)
        else:t.init(n,t.models[n])
        jobs.extend((n,s,ms) for ms in (10,20,40,80) for s in (7,8,9,10))
    with get_context('fork').Pool(6) as pool:
        out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    for k in range(0,len(out),4):print(out[k][0], [v for j,v in out[k:k+4]])
    (t.root/'r38_ramp.json').write_text(json.dumps(out))
