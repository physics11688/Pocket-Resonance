"""Sensitivity to uniformly shifted device resonances vs unchanged reference."""
from period_glide import *
def measure(job):
    k,p,u=job
    wave,fl=G.simulate_glide(k,p,u)
    out={}
    for name,tr in [('period',periodic(wave,fl)),('fft30',track(wave,fl,30,True))]:
        vals=F.T.transitions(tr,u)
        out[name]=[a.get('settle_ms') for a in (vals[:2] if u else vals[-2:])]
    return out
if __name__=='__main__':
    ds={n+'_'+str(w):dict(designs()[n],_warp_cents=w) for n in ('S0','S5','S7') for w in (-2,2.5,4)}
    with F.Pool(6) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    keys=[(k,p,u) for k in ['trumpet',*ds] for p in (2000,4000) for u in (True,False)]
    with F.Pool(7) as pool:
        vals=pool.map(measure,keys,chunksize=1)
    print(json.dumps(list(zip(keys,vals)),allow_nan=False,default=float))
