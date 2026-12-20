"""Fixed h2 length. Explore on 60 reference hits, then test frozen choice."""
from trim_range import *
import sys
root=Path(__file__).resolve().parent
if __name__=='__main__':
    d=json.loads((root.parent/'results/c08_try_h2.json').read_text())
    previous=json.loads((root/'local_bore.json').read_text())['results']
    Q=A.P.Q7
    m=Q.E.Model(np.arange(170,1600.1,.5))
    check=len(sys.argv)>1
    tags=['base','old',sys.argv[1]] if check else (list('efgh') if 'SECOND' in __import__('os').environ else ['base','old','a','b','c','d'])
    info={};files=[]
    with tempfile.TemporaryDirectory() as tmp:
        for tag in tags:
            t=d['termination'].copy()
            p=previous['h2_0' if tag=='base' else 'h2_1.5']['main']
            if tag not in ('base','old'):
                t['bleed_d_mm']+=.24
                t['absorber_L_mm']+=dict(a=0,b=-3,c=3,d=-6,e=-3,f=-3,g=-4,h=-3)[tag]
                t['bleed_L_mm']+=dict(e=3,f=5,g=5,h=7).get(tag,0)
            design=dict(model='c08',main=p,termination=t,chamber_r_mm=d['chamber_r_mm'])
            fn=str(Path(tmp)/(tag+'.json'))
            Path(fn).write_text(json.dumps(design));files.append(fn)
            ev,dc=Q.load(fn)
            info[tag]=dict(design=design,worst_dB=float(max(Q.E.db(ev(m)[1],m.gt))),
              dc_ratio=[float((A.R.mp(q)+dc(q))/(A.R.mp(q)+A.R.trumpet(q))) for q in np.linspace(.0001,.0005,41)])
        names=A.P.prepare(files)[1:]
        with get_context('fork').Pool(7) as pool:
            hits=json.loads((root/'trim_range.json').read_text())['matched']
            if check:
                jobs=[(i,r,p) for i in range(2,9) for r in (.69,.735,.76,.79,.84,.86,.89,.94) for p in (1750,2500,2750)]
                refs=pool.map(trial,[('trumpet',*k) for k in jobs])
                hits=[(k,v) for k,v in zip(jobs,refs) if v[0]=='target']
            for tag,n in zip(tags,names):
                rows=pool.map(trial,[(n,*k) for k,v in hits])
                good=[r[0]=='target' and abs(1200*np.log2(r[1]/v[1]))<=10 for r,(k,v) in zip(rows,hits)]
                info[tag].update(scores=[int(sum(ok for ok,(k,v) in zip(good,hits) if k[0]==i)) for i in range(2,9)],rows=rows)
                print(tag,info[tag]['scores'],sum(good),max(info[tag]['dc_ratio']),info[tag]['worst_dB'],file=sys.stderr,flush=True)
    print(json.dumps(dict(keys=[k for k,v in hits],results=info),allow_nan=False))
