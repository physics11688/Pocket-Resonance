from r22 import *
c=copy.deepcopy(base19)
c['main'][1]+=.22
c['main'][3]+=.12
models22={'R22C':c}
if __name__=='__main__':
    keys=json.loads((root/'r19_check.json').read_text())['keys']+json.loads((root/'r21_hold.json').read_text())['keys']
    keys+=[[i,p,r] for i in (7,8) for p in (2950,3550) for r in (.852,.864,.875)]
    out=dict(keys=keys)
    for n,m in models22.items():
        init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(slot,[(n,*k) for k in keys],chunksize=1)
            hold=[drift(v['hz']) for v in pool.map(loop,[(n,3,p,r,1) for p in (2250,3500) for r in (.75,.77)])]
        out[n]=dict(rows=rows,hold=hold)
        print(n,hold,[sum(c!=None and abs(c)<=30 for t,c in rows[j:j+6]) for j in range(0,36,6)],flush=True)
        for j,h in [(36,8),(52,6)]:
            print([sum(t!=None for t,c in rows[a:a+h]) for a in (j,j+h)],sum(x[0]!=None and y[0]!=None for x,y in zip(rows[j:j+h],rows[j+h:j+2*h])),flush=True)
        (root/'r22c_check.json').write_text(json.dumps(out))
