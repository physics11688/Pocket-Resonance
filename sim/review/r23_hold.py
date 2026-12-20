from r23_check import *
if __name__=='__main__':
    keys=[(i,p,r) for i in (2,3,4,5,6,7,8) for p in (2350,3250) for r in (.785,.825,.857)]
    keys+=[(i,p,r) for i in (7,8) for p in (3050,3450) for r in (.862,.868)]
    out=dict(keys=keys)
    for n,m in dict(R22A=variant(1),R16E=base19,**models23).items():
        init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(slot,[(n,*k) for k in keys],chunksize=1)
        out[n]=rows
        print(n,[sum(c!=None and abs(c)<=30 for t,c in rows[j:j+6]) for j in range(0,42,6)],sum(a[0]!=None and b[0]!=None for a,b in zip(rows[42:46],rows[46:])),flush=True)
        (root/'r23_hold.json').write_text(json.dumps(out))
