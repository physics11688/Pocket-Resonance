"""Linux, default environment. Pass one or more design files."""
from joint_fit import *
from trim_range import trial
import sys,tempfile
def audit(d):
    x=np.r_[d['main'],list(d['termination'].values())]
    z,g=C.evaluate(m,x[:-10],x[-10:],n=160)
    db=C.E.db(g,m.gt)
    dc=[ratio(x,q) for q in np.linspace(.0001,.0005,41)]
    e=abs(z-m.zt)/abs(m.zt)
    peaks=[np.argmax(abs(m.zt)*(abs(m.f-f)<45)) for f in C.E.TARGET]
    return dict(cc=x[-8]+x[-5],dc=[min(dc),max(dc)],worst=max(db),mean_power_db=10*np.log10(np.mean(10**(db/10))),
                peak_error=e[peaks].tolist(),mean_error=e[peaks].mean())
if __name__=='__main__':
    m=C.E.Model(np.arange(170,1600.01,.25))
    designs=dict(f=base)
    for path in sys.argv[1:]:
        designs[Path(path).stem]=json.loads(Path(path).read_text())
    stats={k:audit(d) for k,d in designs.items()}
    print(json.dumps(stats),file=sys.stderr,flush=True)
    if len(designs)>4:sys.exit()
    with tempfile.TemporaryDirectory() as tmp:
        files=[]
        for k,d in designs.items():
            fn=Path(tmp)/(k+'.json')
            fn.write_text(json.dumps(d));files.append(str(fn))
        names=A.P.prepare(files)
        jobs=[(i,r,p) for i in range(2,9) for r in (.69,.735,.76,.79,.84,.86,.89,.94) for p in (1750,2500,2750)]
        with get_context('fork').Pool(7) as pool:
            refs=pool.map(trial,[('trumpet',*k) for k in jobs])
            hits=[(k,v) for k,v in zip(jobs,refs) if v[0]=='target']
            for tag,n in zip(designs,names[1:]):
                rows=pool.map(trial,[(n,*k) for k,v in hits])
                good=[r[0]=='target' and abs(1200*np.log2(r[1]/v[1]))<=10 for r,(k,v) in zip(rows,hits)]
                score=[sum(int(ok) for ok,(k,v) in zip(good,hits) if k[0]==i) for i in range(2,9)]
                stats[tag].update(scores=score,rows=rows)
                print(tag,score,sum(score),file=sys.stderr,flush=True)
    print(json.dumps(dict(stats=stats,hits=hits),allow_nan=False))
