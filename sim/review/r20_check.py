from r20 import *
best=min(json.loads((root/'r20.json').read_text()))[1]
candidates={'R20A':best,'R20B':best[:3]+[[10,1.2,83]]}
if __name__=='__main__':
    keys=[(i,p,r) for i in (2,3,5,6,7,8) for p in (2050,3150) for r in (.775,.815,.855)]
    out=dict(keys=keys)
    for n,k in candidates.items():
        L._Z[n]=impulse20(k)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(slot,[(n,*q) for q in keys],chunksize=1)
            hold=[drift(v['hz']) for v in pool.map(loop,[(n,3,p,r,1) for p in (2250,3500) for r in (.75,.77)])]
        out[n]=dict(key=k,rows=rows,hold=hold)
        print(n,hold,flush=True)
        for j in range(0,len(rows),6):
            b=rows[j:j+6]
            print(keys[j][0],sum(c!=None and abs(c)<=30 for t,c in b),[t for t,c in b],flush=True)
        (root/'r20_check.json').write_text(json.dumps(out))
