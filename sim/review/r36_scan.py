import r36 as r
from r36 import *
def shape(i,d):
    m=copy.deepcopy(modelsF['F'])
    m['main'][i]+=d
    return m
def scan(k):
    m=shape(*k)
    init('scan',m)
    return [k,trial(('scan',5,4,50,0,False,0)),run(m,0,36181)['max_ratio']]
if __name__=='__main__':
    r.par=settings(20)
    with get_context('fork').Pool(7) as pool:out=pool.map(scan,[(i,d) for i in range(14) for d in (-.2,.2)],chunksize=1)
    (root/'r36_scan.json').write_text(json.dumps(out))
    print(sorted(out,key=lambda v:v[1][3])[:5])
