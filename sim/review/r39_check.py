from r39 import *
cases={'D':models['D'],'E':shape(10,-.25),'G':shape(3,-.25),'H':shape(2,-.25)}
for n in ('G','H'):
    cases[n]['main'][0]+=.2
if __name__=='__main__':
    t.par=r.par=settings(20)
    out={}
    for n,m in cases.items():
        init(n,m)
        dc=[run(m,0,k) for k in range(39100,39106)]
        print(n,sum(v['over_at_10pct'] for v in dc),noise(m),flush=True)
        out[n]=dict(dc=dc)
    with get_context('fork').Pool(7) as pool:
        for n in cases:
            a=pool.map(ramp.trial,[(n,s,ms) for ms in (10,20,40,80) for s in (7,8,9,10)],chunksize=1)
            b=pool.map(t.trial,[(n,i,9,0) for i in range(2,7)]+[(n,3,9,-200)],chunksize=1)
            c=r.trial((n,5,4,50,0,False,0))
            out[n].update(attack=a,notes=b,slur=c)
            print(n,[x[1] for x in a],[x[4][-1][1] for x in b],b[-1][3],c,flush=True)
    (root/'r39_check.json').write_text(json.dumps(out))
