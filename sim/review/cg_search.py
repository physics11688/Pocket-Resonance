"""Forte upward glide, fixed 10 s driver. Vary one DA23 bore radius in mm."""
from period_shift import *
def cg_models():
    out={'S0':designs()['S0']}
    for i in range(14):
        for s in [-1,1]:
            d=designs()['S0']
            d['main'][i]+=.18*s
            out[f'CG{i}'+('p' if s>0 else 'm')]=d
    for i in (2,4):
        d=designs()["S0"];d["main"][i]+=.09 if i==2 else -.09
        out["half"+str(i)]=d
    return out
def calc(item):
    n,d=item
    if d is not None:
        k,z=prep(item);F.L._Z[k]=z
    a=measure((n,4000,True))
    print(n,a['period'],a['fft30'],file=sys.stderr,flush=True)
    return n,a
if __name__=='__main__':
    ds=cg_models()
    if len(sys.argv)==1: ds={k:v for k,v in ds.items() if not k.startswith('half')}
    if len(sys.argv)>1:
        ds={n+'_'+str(w):dict(ds[n],_warp_cents=w) for n in sys.argv[1:] for w in (-2,2.5,4)}
    with F.Pool(7) as pool:print(json.dumps(dict(pool.map(calc,[('trumpet',None),*ds.items()],chunksize=1)),default=float))
