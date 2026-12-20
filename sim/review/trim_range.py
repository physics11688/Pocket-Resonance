"""Matched attack screen; Linux fork. No measured SPL or player data."""
import json,tempfile
from pathlib import Path
from multiprocessing import get_context
import numpy as np
import attack_ramps as A

def trial(job):
    n,i,r,p=job
    target=116.5*i
    v=A.simulate(n,target*r,p)
    if v is None or v[2]>.0005:return ['invalid']
    a=A.ST.analyze(v[0],p,target)
    return [a['classification'],a.get('f_Hz'),float(v[1][-6615:].mean()*1000)]

if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    Q=A.P.Q7
    f=np.unique(np.r_[np.arange(170,1601,.5),116.5*np.arange(2,9)])
    m=Q.E.Model(f)
    info={}; files=[]
    with tempfile.TemporaryDirectory() as tmp:
        for label,src,extra in [('C09','a2',4),('C10','g4',8)]:
            for mm in (0,extra):
                d=json.loads((root/'results'/('c08_try_'+src+'.json')).read_text())
                d['main'][-1]+=mm/1000
                tag=label+'+'+str(mm)
                fn=str(Path(tmp)/(tag+'.json'))
                Path(fn).write_text(json.dumps(d))
                files.append(fn)
                ev,dc=Q.load(fn)
                z,g=ev(m)
                db=Q.E.db(g,m.gt)
                info[tag]=dict(outlet_dB=db[np.searchsorted(f,116.5*np.arange(2,9))].tolist(),
                    worst_dB=float(max(db)),dc_ratio=[float((A.R.mp(q)+dc(q))/(A.R.mp(q)+A.R.trumpet(q))) for q in (.0001,.0002,.0004)])
        names=A.P.prepare(files)
        jobs=[(i,r,p) for i in range(2,9) for r in (.67,.72,.75,.77,.82,.87,.92,.97) for p in (1500,2250,3000)]
        with get_context('fork').Pool(7) as pool:
            refs=pool.map(trial,[('trumpet',*k) for k in jobs])
            hits=[(k,v) for k,v in zip(jobs,refs) if v[0]=='target']
            for tag,n in zip(info,names[1:]):
                rows=pool.map(trial,[(n,*k) for k,v in hits])
                good=[r[0]=='target' and abs(1200*np.log2(r[1]/v[1]))<=10 for r,(k,v) in zip(rows,hits)]
                info[tag].update(scores=[int(sum(ok for ok,(k,v) in zip(good,hits) if k[0]==i)) for i in range(2,9)],rows=rows)
    print(json.dumps(dict(ref=list(zip(jobs,refs)),matched=hits,results=info),allow_nan=False))
