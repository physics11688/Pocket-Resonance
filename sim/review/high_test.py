from joint_fit import *
from trim_range import trial
import joint_check as J, g02_retention as G, sys
if __name__=='__main__':
    data=json.loads((root/'joint_results.json').read_text())
    f=data['fresh']
    sets=[data['hits'],[[k,v] for k,v in zip(f['keys'],f['rows'][0]) if v[0]=='target']]
    J.m=C.E.Model(np.arange(170,1600.01,.25))
    names=A.P.prepare([str(Path(p).resolve()) for p in sys.argv[1:]])[1:]
    with get_context('fork').Pool(7) as pool:
        for n in names:
            result=J.audit(json.loads(Path(n+'.json').read_text()))
            for label,hits in zip(['original','extra'],sets):
                rows=pool.map(trial,[(n,*k) for k,v in hits])
                good=[r[0]=='target' and abs(1200*np.log2(r[1]/v[1]))<=10 for r,(k,v) in zip(rows,hits)]
                score=[sum(int(ok) for ok,(k,v) in zip(good,hits) if k[0]==i) for i in range(2,9)]
                result[label]=dict(scores=score,rows=rows)
                print(Path(n).name,score,sum(score),flush=True)
            hold=pool.map(G.run,[(n,5,r,p,s,100,.18) for r in (.76,.79,.84) for p in (1750,2500) for s in (-1,1)])
            for row in hold:
                for key in ['name','rows','initial']:row.pop(key,None)
            result['hold']=hold
            print(sum(a['valid'] and a['return_delta_cent'] is not None and abs(a['return_delta_cent'])<=30 for a in hold),flush=True)
            Path(n+'_test.json').write_text(json.dumps(result,allow_nan=False))
