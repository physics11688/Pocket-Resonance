from r36_check import *
import r33
from r36_noise import noise
models={'F':modelsF['F'],'A':models36['R36A'],'B':copy.deepcopy(models36['R36A'])}
models['B']['termination']['bleed_d_mm']+=.2
for n,delta in [('C',.11),('D',.14)]:
    models[n]=copy.deepcopy(models['A'])
    models[n]['termination']['bleed_d_mm']+=delta
def test(job):
    n,i,d,s=job
    f0,m,h=par[i-2]
    target=i*116.5
    levels=np.array([25,50,100,125,150,175,200,0]) if d else np.array([])
    p=r33.play(n,f0,s*target,dict(mu300=m*f0/300,h0=h,b=.012,Ql=20),levels*d,17640)
    assert np.isfinite(p).all()
    v=r33.measure(p,target)
    ok=[x is not None and abs(x)<=30 for x in v[:20]]
    onset=next((100*j for j in range(18) if all(ok[j:])),None)
    center=v[19]
    limit=0
    for j,k in enumerate(levels):
        if not k or center is None or any(x is None or abs(x-center)>30 for x in v[20+4*j:24+4*j]):break
        limit=int(k*d)
    return [onset,center,limit,v[-1]]
if __name__=='__main__':
    par=r.par=settings(20)
    jobs=[]
    out={}
    for n,m in models.items():
        init(n,m)
        jobs.extend([(n,2,0,s) for s in (7,8,9,10)]+[(n,i,d,9) for i in (3,6) for d in (-1,1)])
        out[n]=[run(m,0,j) for j in range(37001,37006)]
        print(n,sum(a['over_at_10pct'] for a in out[n]),min(a['min_margin'] for a in out[n]),noise(m),flush=True)
    with get_context('fork').Pool(6) as pool:
        out['tests']=list(zip(jobs,pool.map(test,jobs,chunksize=1)))
        out['slur']=pool.map(r.trial,[(n,5,4,50,0,False,0) for n in models])
    for v in out['tests']:print(v)
    print(out['slur'])
    (root/'r37.json').write_text(json.dumps(out,indent=1))
