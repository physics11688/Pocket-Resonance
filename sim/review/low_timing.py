"""Refine dominant peak near the detected frequency. Keep original scores."""
from low_gate import *
def refine(item):
    k,d=item
    if d:
        z=F.EV.z_of(F._file(d,k),F._F)
        F.L._Z[k]=np.fft.irfft(z,F.L.NFFT)[:F.L.NFFT//2]
    out=[]
    for pm,r in [grid[j] for j in (2,3,11,12,13,21,22)]:
        p,_=F.L.simulate(k,231.5*r,pm)
        hz,rms,_=F.L.analyse(p,pm)
        if hz<=0 or rms<50:
            out.append(None);continue
        def estimate(t):
            x=p[-round(t*F.L.FS):]
            spec=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),262144))
            f=np.fft.rfftfreq(262144,1/F.L.FS)
            i=np.argmax(spec*(abs(f-hz)<8))
            a,b,c=np.log(spec[i-1:i+2])
            return float((i+.5*(a-c)/(a-2*b+c))*f[1])
        amp=np.std(p[:(len(p)//441)*441].reshape(-1,441),axis=1)
        def crossing(level):
            hits=np.flatnonzero(np.convolve((amp>=level).astype(int),np.ones(3),"valid")==3)
            return int(hits[0])*10 if len(hits) else None
        out.append([pm,r,float(hz),estimate(.15),estimate(.20),float(rms),crossing(.02*pm),crossing(.9*rms)])
    return k,out
if __name__=='__main__':
    ds=variants()
    with F.Pool(7) as pool:
        print(json.dumps(dict(pool.map(refine,[('trumpet',None)]+[(k,ds[k]) for k in sys.argv[1:]]))))
