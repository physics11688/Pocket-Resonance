"""Transfer test of Doc et al., HAL 04019734 Tables I-II, on different bores.
Only Table I is experimental. No extrapolation to high C."""
from r29 import *
minimum=[1047,1788,2477,3158,4109]
pressure=[1256,2146,2973,3790,4931]
fl=[235,340,467,586,703]
gap=[.242,.218,.190,.172,.168]
def run_doc(k):
    n,j,mode,level=k
    i=j+2
    pm=pressure[j] if level==1.2 else round(level*minimum[j])
    freq=fl[j] if mode=='doc' else 116.5*i*.811
    L.LIP=dict(Ql=20.,b=.012,h0=gap[j]*.001,mu300=9*freq/300) if mode=='doc' else default.copy()
    return slot((n,i,pm,freq/(116.5*i)))
if __name__=='__main__':
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,j,m,l) for n in ('trumpet','F') for m in ('legacy','doc') for l in (.8,1.,1.2,1.5) for j in range(5)]
    with get_context('fork').Pool(7) as pool:out=list(zip(jobs,pool.map(run_doc,jobs,chunksize=1)))
    for j in range(0,len(out),5):print(out[j][0], [v for k,v in out[j:j+5]])
    (root/'r30_doc.json').write_text(json.dumps(out))
