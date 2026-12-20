from r16e_compare import *
from statistics import median
if __name__=='__main__':
    keys=[(i,p,r) for i in range(2,9) for p in (1875,2875) for r in (.765,.805,.845)]
    out=dict(keys=keys)
    for n,m in [('trumpet',None),('C22',mix(0)),('R16E',models['R16E'])]:
        if m:init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(job,[(n,*k) for k in keys])
        out[n]=rows
        for i in range(2,9):
            pairs=[(x,y) for k,x,y in zip(keys,out['trumpet'],rows) if k[0]==i]
            dt=[y[1]-x[1] for x,y in pairs if None not in x+y and max(abs(x[0]),abs(y[0]))<=100]
            print(n,i,sum(y[0]!=None and abs(y[0])<=30 for _,y in pairs),len(dt),median(dt) if dt else None,flush=True)
    (root/'r16_validation.json').write_text(json.dumps(out,allow_nan=False))
