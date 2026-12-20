"""DA23 fixed main bore. Compare 12 up/down transitions per pressure."""
from low_attack import *
def branches():
    out={}
    for j,(d,l) in enumerate([(0,0),(0,-2),(0,2),(-.12,0),(.12,0),(.12,-2),(-.12,2),(.24,-3),(.24,1),(-.2,-3),(-.2,3),(.06,1),(.06,-1),(-.06,1)]):
        a=json.loads((root/'DA23.json').read_text())
        a['termination']['absorber_d_mm']+=d
        a['termination']['absorber_L_mm']+=l
        out['BR'+str(j)]=a
    return out
def glide(item):
    n,d=item
    k,z=prep(item);F.L._Z[k]=z
    out={}
    for pm in (2000.,4000.):
        rows=[F.CF.job((k,pm,u)) for u in (True,False)]
        out[int(pm)]=[min(v['settle_ms'],F.CAP) if v['ok'] and v['settle_ms'] is not None else F.CAP for r in rows for v in F.T.transitions(r[4],r[2])]
        assert len(out[int(pm)])==12 and sum(out[int(pm)])==F.capped(rows,n,pm)
    print(n,[sum(a) for a in out.values()],file=sys.stderr,flush=True)
    return n,out
if __name__=='__main__':
    ds=branches()
    with F.Pool(7) as pool:print(json.dumps(dict(pool.map(glide,ds.items(),chunksize=1)),default=float))
