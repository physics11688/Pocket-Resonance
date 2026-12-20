from r17 import *
models['R17B']=json.loads((root/'r17.json').read_text())['B']['model']
if __name__=='__main__':
    keys=[(i,p,r) for i in range(2,9) for p in (2050,3150) for r in (.775,.815,.855)]
    sk=[(3,p,r,i) for p in (2250,3500) for r in (.75,.79) for i in (2,4)]
    out=dict(keys=keys,slurs=sk)
    for n,m in [('C22',mix(0)),*models.items()]:
        if m:init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(job,[(n,*k) for k in keys])
            sl=[v['hz'] for v in pool.map(slur,[(n,*k) for k in sk])]
            h=[drift(v['hz']) for v in pool.map(loop,[(n,3,p,r,1) for p in (2250,3500) for r in (.75,.77)])]
        out[n]=dict(rows=rows,sl=sl,h=h)
        print(n,[sum(x[0]!=None and abs(x[0])<=30 for x in rows[j:j+6]) for j in range(0,42,6)],np.round(h,1),sum(all(v and abs(1200*np.log2(v/(116.5*i)))<100 for v,i in zip(pair,(3,k[-1]))) for pair,k in zip(sl,sk)),flush=True)
        (root/'r17_check.json').write_text(json.dumps(out,allow_nan=False))
