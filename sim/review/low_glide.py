"""Same simulated pressures; compare legacy 10 ms and longer trackers at 5 ms hop."""
from shift_scan import *
G=F.CF.G
fs=G.FS
def track(p,fl,ms,spectral=False):
    if ms==10:return G.track(p,fl,win=.01)
    w=round(ms*fs/1000)
    out=[]
    for i in np.rint(np.arange(300,len(p)*1000/fs-ms,5)*fs/1000).astype(int):
        seg=p[i:i+w]-p[i:i+w].mean()
        f=0.
        if seg.std()>=50:
            if spectral:
                y=abs(np.fft.rfft(seg*np.hanning(w),4096))
                j=1+np.argmax(y[1:])
                if j<len(y)-1:
                    a,b,c=np.log(y[j-1:j+2]+1e-15)
                    f=(j+np.clip(.5*(a-c)/min(a-2*b+c,-1e-12),-.5,.5))*fs/4096
            else:
                z=np.flatnonzero((seg[:-1]<0)&(seg[1:]>=0))
                if len(z)>=3:
                    x=z+seg[z]/(seg[z]-seg[z+1])
                    f=fs*(len(x)-1)/(x[-1]-x[0])
        out.append([fl[i+w//2],f])
    return np.array(out)
def evaluate(job):
    n,pm,up=job
    p,fl=G.simulate_glide(n,pm,up)
    out={}
    for ms,spec in [(10,False),(20,False),(30,False),(30,True)]:
        tr=track(p,fl,ms,spec)
        vals=F.T.transitions(tr,up)
        out['fft30' if spec else str(ms)]=[None if not a['ok'] else a['settle_ms'] for a in vals]
    return out
if __name__=='__main__':
    ds={k:designs()[k] for k in sys.argv[1:]}
    with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    names=['trumpet',*ds]
    keys=[(k,p,u) for k in names for p in (2000,4000) for u in (True,False)]
    with F.Pool(7) as pool:rows=pool.map(evaluate,keys,chunksize=1)
    print(json.dumps(list(zip(keys,rows)),default=float,allow_nan=False))
