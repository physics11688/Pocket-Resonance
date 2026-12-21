from r41_shapes import *
finalists=options
if __name__=='__main__':
    t.par=r.par=settings(20)
    out={}
    h=116.5*np.array([2,3,4,5,6,8])
    ref=L.impedance('trumpet',h)
    for n,m in finalists.items():
        init(n,m)
        ratio=response(h,m)[0]/ref
        dc=[run(m,0,k) for k in range(41101,41107)]
        out[n]=dict(dc=dc,z_db=(20*np.log10(abs(ratio))).tolist(),phase_deg=np.angle(ratio,deg=True).tolist())
        print(n,sum(v['over_at_10pct'] for v in dc),noise(m),np.round(out[n]['z_db'],1),flush=True)
    with get_context('fork').Pool(7) as pool:
        for n in finalists:
            a=pool.map(ramp.trial,[(n,s,ms) for ms in (10,20,40,80) for s in (7,8,9,10)]+[(n,s,ms) for ms in (15,30,60) for s in (7.5,8.5,9.5)],chunksize=1)
            b=pool.map(t.trial,[(n,i,9,0) for i in range(2,7)]+[(n,3,9,d) for d in (-175,-200)],chunksize=1)
            c=pool.map(r.trial,[(n,5,4,50,0,False,o) for o in (0,19,38,57)])
            out[n].update(attack=a,notes=b,slur=c)
            v=[x[1] for x in a]
            print(n,np.mean(v[:16]),np.mean(v[16:]),[x[4][-1][1] for x in b],b[2][2],[x[3] for x in b[-2:]],[x[3] for x in c],flush=True)
    (root/'r41_check.json').write_text(json.dumps(out))
