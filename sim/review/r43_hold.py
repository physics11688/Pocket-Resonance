from r43 import *
from r33 import trial
import r33
if __name__=='__main__':
    r33.par=settings(20)
    L.impulse('trumpet')
    init('C',base)
    init('B',json.loads((root/'r43b.json').read_text()))
    jobs=[(n,i,d,[25,50,100,125,150,175,200,0],4,9) for n in ('trumpet','C','B') for i in (3,5) for d in (-1,1)]
    with get_context('fork').Pool(6) as pool:out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    (root/'r43_hold.json').write_text(json.dumps(out))
    for j,(s,b) in out:
        lim=0
        for k,v in zip(j[3][:-1],b):
            if any(x is None or abs(x-np.median(s))>30 for x in v):break
            lim=k*j[2]
        print(j[:3],lim)
