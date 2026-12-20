"""Same controls; compare sustained pitch to the sounded reference."""
from low_pair import *
def pitch(job):
    name,n,pm,r=job
    p,_=F.L.simulate(name,116.5*(n+2)*r,pm,T=.8)
    f,rms,_=F.L.analyse(p,pm)
    if f<=0 or rms<50:return None
    x=p[-6615:];s=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),131072))
    freq=np.fft.rfftfreq(131072,1/F.L.FS)
    j=np.argmax(s*(abs(freq-f)<6))
    a,b,c=np.log(s[j-1:j+2]+1e-15)
    return float((j+.5*(a-c)/(a-2*b+c))*freq[1])
if __name__=='__main__':
    ds={k:json.loads((root/(k+'.json')).read_text()) for k in ('DA23','G00','G10')}
    ds['C16']=json.loads((root.parent/'results/pmc_c13.json').read_text())
    with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    keys=[(i,p,r) for i in range(4) for p in (1750,2250,3000) for r in (.68,.72,.75,.78,.81,.84,.87,.9)]
    with F.Pool(7) as pool:
        ref=pool.map(pitch,[('trumpet',*k) for k in keys],chunksize=1)
        hits=[(k,v) for k,v in zip(keys,ref) if v and abs(1200*np.log2(v/(116.5*(k[0]+2))))<=100]
        out=dict(hits=hits)
        for n in ds:
            out[n]=pool.map(pitch,[(n,*k) for k,v in hits],chunksize=1)
    print(json.dumps(out,allow_nan=False))
