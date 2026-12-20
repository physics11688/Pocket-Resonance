"""Explore C12 length and terminal changes using Claude's original scoring. Linux."""
import sys,json,copy
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import feel_robust as F
import numpy as np
def models():
    c=F.load('c12_warp.json')
    out={'C11':F.load('c11_feel_b.json'),'C12':c}
    for i,(mm,d,l) in enumerate([(-6,0,0),(-4,0,0),(-2,0,0),(-6,.10,1),(-4,.10,1),(-2,.10,1),(-6,.18,-2),(-3,.18,-2)]):
        a=copy.deepcopy(c)
        a['main'][-1]+=mm/1000
        a['termination']['absorber_d_mm']+=d
        a['termination']['absorber_L_mm']+=l
        out['P'+str(i) ]={k:a[k] for k in ('model','main','termination','chamber_r_mm')}
    return out
def run(item):
    k,d=item
    fn=F._file(d,k)
    F.L._Z[k]=np.fft.irfft(F.EV.z_of(fn,F._F/2**(d.get('_warp_cents',0)/1200)),F.L.NFFT)[:F.L.NFFT//2]
    dc,db=F.static(d,k)
    rows=[F.CF.job((k,4000.,up)) for up in (True,False)]
    cap=F.capped(rows,k,4000.)
    print(k,cap,dc,db,file=sys.stderr,flush=True)
    return k,[float(cap),dc,db]
if __name__=='__main__':
    ds=models()
    if len(sys.argv)==1:
        with F.Pool(7) as pool:print(json.dumps(dict(pool.map(run,ds.items()))))
    else:
        tests={}
        for name in sys.argv[1:]:
            rng=np.random.default_rng(7)
            for i,w in enumerate([0,-2,4,2.5,2.5,2.5]):
                d=ds[name] if i<3 else F.perturb(ds[name],rng)
                tests[name+'_'+str(i)]=dict(d,_warp_cents=w)
        print(json.dumps(F.feel_many(tests,7),default=float))
