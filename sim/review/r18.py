from r17_check import *
def trace(k):
    n,i,p,r,ramp=k
    x=L.simulate(n,116.5*i*r,p,T=1.6,ramp=ramp)[0]
    def metrics(x):
        f,rms,_=L.analyse(x,p)
        amp=x.reshape(-1,441).std(axis=1)
        def hit(t):
            h=np.flatnonzero(np.convolve((amp>=t).astype(int),np.ones(3),'valid')==3)
            return int(h[0]*10) if len(h) else None
        return [round(1200*np.log2(f/(116.5*i)),1) if f else None,round(float(rms),1),hit(.9*rms),hit(100)]
    return [metrics(x[:35280]),metrics(x)]
if __name__=='__main__':
    for n,m in models.items():init(n,m)
    keys=[(i,p,r,t) for t in (.02,.037) for i in (5,6,7) for p in (2050,3150) for r in (.775,.815,.855)]
    with get_context('fork').Pool(7) as pool:
        d={n:pool.map(trace,[(n,*k) for k in keys],chunksize=1) for n in models}
    (root/'r18.json').write_text(json.dumps(dict(keys=keys,**d)))
