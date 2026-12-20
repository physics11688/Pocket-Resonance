"""Normalized lag correlation. First strong peak near global maximum. 150-1300 Hz."""
from low_glide import *
def periodic(p,fl):
    w=round(.03*fs)
    out=[]
    for i in np.rint(np.arange(300,len(p)*1000/fs-30,5)*fs/1000).astype(int):
        x=p[i:i+w]-p[i:i+w].mean()
        hz=0.
        if x.std()>=50:
            m=int(fs/150)+2
            c=np.fft.irfft(abs(np.fft.rfft(x,2048))**2,2048)[:m]
            e=np.r_[0,np.cumsum(x*x)]
            lag=np.arange(m)
            c/=np.sqrt(np.maximum(e[w-lag]*(e[w]-e[lag]),1e-18))
            peaks=1+np.flatnonzero((c[1:-1]>c[:-2])&(c[1:-1]>=c[2:]))
            peaks=peaks[peaks>=int(fs/1300)]
            if peaks.size and max(c[peaks])>=.8:
                j=peaks[c[peaks]>=max(.8,max(c[peaks])-.05)][0]
                a,b,d=c[j-1:j+2]
                hz=fs/(j+.5*(a-d)/(a-2*b+d))
        out.append([fl[i+w//2],hz])
    return np.array(out)
def check(job):
    n,pm,up=job
    p,fl=G.simulate_glide(n,pm,up)
    tr=periodic(p,fl)
    return dict(period=[a.get('settle_ms') for a in F.T.transitions(tr,up)])
if __name__=='__main__':
    ds={k:designs()[k] for k in sys.argv[1:]}
    with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    keys=[(k,p,u) for k in ['trumpet',*ds] for p in (2000,4000) for u in (True,False)]
    with F.Pool(7) as pool:rows=pool.map(check,keys,chunksize=1)
    print(json.dumps(list(zip(keys,rows)),default=float,allow_nan=False))
