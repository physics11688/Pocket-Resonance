"""Fixed-lip pressure sampling. K in Pa/Hz, not a fitted threshold."""
from r29 import *
if __name__=='__main__':
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,i,116.5*i*k,r,m,5) for n in ('trumpet','F') for m in ('legacy','full')
          for i in PRIMARY for r in ([.811,.869] if i==8 else [.811]) for k in (2,4,6,8,10)]
    with get_context('fork').Pool(7) as pool:
        out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    (root/'r30.json').write_text(json.dumps(out))
