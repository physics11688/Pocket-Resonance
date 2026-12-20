"""From breath start: 40 ms centered frames, 10 ms hop, 100 ms of consecutive centers."""
from low_pair import *
def measure(p,t,pm):
    fs=F.L.FS
    frames=np.lib.stride_tricks.sliding_window_view(p,round(.04*fs))[::round(.01*fs)]
    x=frames-frames.mean(1,keepdims=True)
    w=np.hanning(x.shape[1])
    y=abs(np.fft.rfft(x*w,8192))[:,:400]
    i=y[:,1:].argmax(1)+1
    j=np.arange(len(i))
    a,b,c=[np.log(1e-15+y[j,np.minimum(i+h,399)]) for h in [-1,0,1]]
    f=(i+np.clip(.5*(a-c)/np.minimum(a-2*b+c,-1e-12),-.5,.5))*fs/8192
    amp=y[j,i]*np.sqrt(2)/w.sum()
    def first(cents,level):
        good=(abs(1200*np.log2(f/t))<=cents)&(amp>=level)
        good[:3]=False # first eligible window starts at 30 ms
        hit=np.flatnonzero(np.convolve(good.astype(int),np.ones(11),'valid')==11)
        return int(20+10*hit[0]) if hit.size else None
    return [first(100,max(50,.02*pm)),first(50,max(50,.02*pm)),first(50,.2*pm)]
def trial_attack(job):
    n,pm,r=job
    p,_=F.L.simulate(n,231.5*r,pm,T=1.4,ramp=.02)
    assert np.isfinite(p).all()
    return measure(p,231.5,pm)
if __name__=='__main__':
    ds=candidates()
    names=['trumpet','C12','L4_-1','B5_1']
    keys=[(p,r) for p in (1250,1750,2250,3000) for r in (.68,.72,.76,.80,.84,.88)]
    with F.Pool(6) as pool:F.L._Z.update(dict(pool.map(prep,[(k,ds[k]) for k in names[1:]])))
    out=dict(keys=keys)
    with F.Pool(7) as pool:
        for n in names:
            out[n]=pool.map(trial_attack,[(n,*k) for k in keys],chunksize=1)
            print(n,out[n][12],file=sys.stderr,flush=True)
    print(json.dumps(out,allow_nan=False))
