"""Same controls for C4/G4. Linux fork, same 450 ms attack as feel_robust."""
from low_gate import *
def candidates():
    m=variants()
    ds={k:m[k] for k in ('C12','P2','L4_-1')}
    for i in (0,1,3,5,7,9,11,13):
        for s in (-1,1):
            a=copy.deepcopy(m['L4_-1'])
            a['main'][i]+=.10*s
            ds[f'B{i}_{s}']=a
    return ds
def trial(job):
    name,n,pm,r=job
    t=F.LA.TARGETS[n]
    p,_=F.L.simulate(name,t*r,pm)
    hz,rms,_=F.L.analyse(p,pm)
    # Earliest 30 ms of consecutive 10 ms blocks over 90% of tail RMS
    a=np.std(p[:len(p)//441*441].reshape(-1,441),axis=1)
    hits=np.flatnonzero(np.convolve((a>=.9*rms).astype(int),np.ones(3),'valid')==3)
    return [float(hz),float(rms),int(10*hits[0]) if len(hits) and hz>0 else None]
def ok(n,v):
    return v[1]>50 and abs(1200*np.log2(max(v[0],1)/F.LA.TARGETS[n]))<50
def prep(item):
    name,d=item
    z=F.EV.z_of(F._file(d,name),F._F/2**(d.get('_warp_cents',0)/1200))
    return name,np.fft.irfft(z,F.L.NFFT)[:F.L.NFFT//2]
def run(ds,keys):
    with F.Pool(7) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    results={}
    with F.Pool(7) as pool:
        for n in ['trumpet',*ds]:
            rows=pool.map(trial,[(n,*key) for key in keys],chunksize=2)
            results[n]=rows
            print(n,[[sum(ok(i,v) for k,v in zip(keys,rows) if k[0]==i and (k[1]<3000)==weak) for i in (0,1)] for weak in (False,True)],file=sys.stderr,flush=True)
    print(json.dumps(dict(keys=keys,results=results),allow_nan=False))
if __name__=='__main__':
    ds=candidates()
    if len(sys.argv)>1:
        keys=[(i,p,r) for i in (0,1) for p,r in grid+[(p,r) for p in (1250,1750,2250) for r in (.68,.72,.76,.8,.84,.88)]]
        run({n:ds[n] for n in sys.argv[1:]},keys)
    else:
        run(ds,[(i,p,r) for i in (0,1) for p in (3000,5000,7000) for r in (.65,.7,.75,.8,.85)])
