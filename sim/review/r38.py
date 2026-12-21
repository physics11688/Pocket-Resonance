"""R37 follow-up. Time stamps are 40 ms window centres, 10 ms hop."""
from r37 import models, r33, settings, init, L, np, get_context, root, json

def track(p,target):
    w=np.lib.stride_tricks.sliding_window_view(p,1764)[::441]
    rms=w.std(1)
    sp=abs(np.fft.rfft((w-w.mean(1,keepdims=True))*np.hanning(1764),8192))
    j=19+sp[:,19:279].argmax(1)
    a,b,c=np.log(np.maximum(sp[np.arange(len(j))[:,None],j[:,None]+[-1,0,1]],1e-12)).T
    hz=(j+np.clip(.5*(a-c)/np.minimum(a-2*b+c,-1e-12),-.5,.5))*44100/8192
    return rms,1200*np.log2(hz/target)

def trial(job):
    name,i,s,depth=job
    f,m,h=par[i-2]
    target=116.5*i
    shifts=[-25,-50,-100,-125,-150,-175,depth]+[0]*6 if depth else []
    p=r33.play(name,f,s*target,dict(mu300=m*f/300,h0=h,b=.012,Ql=20),shifts,17640)
    assert np.isfinite(p).all()
    start=12*17640 if depth else 0
    center=0.
    if depth:
        center=float(np.median(r33.measure(p[17*4410:20*4410],target)))
    rms,c=track(p[start:],target)
    def settle(tol):
        good=(abs(c-center)<=tol)&(rms>=100)
        n=int(np.cumprod(good[::-1]).sum())
        return 20+10*(len(c)-n) if n>=30 else None
    ix=np.flatnonzero(rms>=100)
    return [round(center,2),20+10*int(ix[0]) if len(ix) else None,
            settle(30),settle(10),[[round(float(rms[k])),round(float(c[k]),2) if rms[k]>=100 else None]
                                  for k in range(8,len(c),10)]]

if __name__=='__main__':
    par=settings(20)
    jobs=[]
    for name in ('trumpet','F','A','D'):
        if name=='trumpet':L.impulse(name)
        else:init(name,models[name])
        jobs.extend((name,2,s,0) for s in (7,8,9,10))
        jobs.extend((name,3,9,d) for d in (-175,-200))
    with get_context('fork').Pool(6) as pool:
        out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    for j,v in out:print(j,v[:4],v[4][3],v[4][-1])
    (root/'r38.json').write_text(json.dumps(out))
