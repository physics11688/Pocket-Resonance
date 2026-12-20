from r15_fit import *
import statistics
if __name__=='__main__':
    candidates=json.loads((root/'r15_fit.json').read_text())
    def score(a):
        return max(map(drift,a['sweeps']))+10*max(0,a['loud']+35)+1000*max(0,a['dc']['max_ratio']-1.05)
    a=min(candidates,key=score)
    print('index',candidates.index(a),flush=True)
    keys=[(i,p,r) for i in range(2,9) for p in (2100,3350) for r in (.74,.78,.82)]
    sweeps=[(3,p,r,1) for p in (2100,3350) for r in (.745,.765,.785)]
    data=dict(keys=keys,sweeps=sweeps,index=candidates.index(a))
    for n,m in [('trumpet',None),('C20',c20),('R14',base),('R15',a['model'])]:
        if m:init(n,m)
        with get_context('fork').Pool(6) as pool:
            rows=pool.map(job,[(n,*k) for k in keys])
            sw=[v['hz'] for v in pool.map(loop,[(n,*k) for k in sweeps])]
        data[n]=dict(rows=rows,sw=sw)
        if m:data[n].update(dc=run(m,0,6712),loud=float(max(LP.rel_dBA(f,response(f,m)[1],abs(x*y)))))
        print(n,[round(drift(h),1) for h in sw],data[n].get('dc'),data[n].get('loud'),flush=True)
        for i in range(2,9):
            g=[(r,v) for k,r,v in zip(keys,data['trumpet']['rows'],rows) if k[0]==i]
            dt=[v[1]-r[1] for r,v in g if None not in r+v and max(abs(v[0]),abs(r[0]))<=100]
            print(i,sum(v[0]!=None and abs(v[0])<=30 for r,v in g),len(dt),statistics.median(dt) if dt else None,flush=True)
        (root/'r15_eval.json').write_text(json.dumps(data,allow_nan=False))
