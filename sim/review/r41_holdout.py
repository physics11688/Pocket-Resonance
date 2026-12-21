from r41_shapes import *
if __name__=='__main__':
    t.par=r.par=settings(20)
    out={}
    designs={'D':models['D'],'Q':finalists['Q'],**options}
    for n,m in designs.items():init(n,m)
    with get_context('fork').Pool(7) as pool:
        for n in designs:
            a=pool.map(ramp.trial,[(n,s,ms) for ms in (25,55) for s in (7.25,8.25,9.25)],chunksize=1)
            c=pool.map(r.trial,[(n,5,4,ms,lag,False,31) for ms in (35,75,110) for lag in (-12,12)],chunksize=1)
            out[n]=dict(attack=a,slur=c)
            print(n,[x[1] for x in a],[x[3] for x in c],[x[2] for x in c],flush=True)
    (root/'r41_holdout.json').write_text(json.dumps(out))
