"""Paired C4 from-rest test on the feel_robust grid. Linux fork."""
from forte_pair import *
grid=[(p,r) for p in (3000,5000,7000) for r in F.RAT]
def variants():
    m=models()
    ds={k:m[k] for k in ('C12','P2')}
    for i in (0,2,4,6,8,10,12,13):
        for s in (-1,1):
            a=copy.deepcopy(m['P2'])
            a['main'][i]+=.16*s
            ds[f'L{i}_{s}']=a
    return ds
def row(item):
    name,d=item
    if d is not None:
        z=F.EV.z_of(F._file(d,name),F._F/2**(d.get('_warp_cents',0)/1200))
        F.L._Z[name]=np.fft.irfft(z,F.L.NFFT)[:F.L.NFFT//2]
    target=F.LA.TARGETS[0]
    out=[]
    for i,(pm,r) in enumerate(grid):
        p,_=F.L.simulate(name,target*r,pm)
        hz,rms,_=F.L.analyse(p,pm)
        out.append([float(hz),float(rms)])
    hits=[i for i,(hz,rms) in enumerate(out) if rms>50 and abs(1200*np.log2(max(hz,1)/target))<50]
    print(name,hits,file=sys.stderr,flush=True)
    return name,dict(hits=hits,rows=out)
if __name__=='__main__':
    ds=variants()
    if len(sys.argv)>1:
        tests={}
        for k in sys.argv[1:]:
            rng=np.random.default_rng(7)
            for i,w in enumerate([0,-2,4,2.5,2.5,2.5]):
                d=ds[k] if i<3 else F.perturb(ds[k],rng)
                tests[k+'_'+str(i)]=dict(d,_warp_cents=w)
        ds=tests
    with F.Pool(7) as pool:
        print(json.dumps(dict(grid=grid,results=dict(pool.map(row,[('trumpet',None),*ds.items()],chunksize=1))),allow_nan=False))
