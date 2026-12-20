"""Fixed length h2, linearized peak shift design, nonlinear matched validation."""
from trim_range import *
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    hits=json.loads((root/'trim_range.json').read_text())['matched']
    d=json.loads((root.parent/'results/c08_try_h2.json').read_text())
    base=np.array(d['main'])
    Q=A.P.Q7
    grid=116.5*np.arange(2,9)[:,None]+np.arange(-40,40.01,.25)
    m=Q.E.Model(grid.flatten())
    with tempfile.TemporaryDirectory() as tmp:
        def save(tag,p):
            fn=Path(tmp)/(tag+'.json')
            fn.write_text(json.dumps(dict(d,main=p.tolist())))
            return str(fn)
        def peaks(p):
            z=abs(Q.load(save('test',p))[0](m)[0]).reshape(grid.shape)
            j=z.argmax(axis=1);i=np.arange(7)
            assert min(j)>0 and max(j)<grid.shape[1]-1
            a,b,c=[np.log(z[i,j+k]) for k in (-1,0,1)]
            return grid[i,j]+.125*(a-c)/(a-2*b+c)
        f0=peaks(base)
        J=np.array([(peaks(base+e)-peaks(base-e))/.04 for e in .02*np.eye(len(base))[:-1]]).T
        target=np.array([0,0,0,-3,0,0,0])
        if "--g4" in sys.argv:
            target=np.array([0,-2,0,0,0,0,0])
        else:
            J[:,-2:]=0  # hold terminal radii fixed
        delta=np.linalg.lstsq(np.vstack([J,np.eye(J.shape[1])*2]),np.r_[target,np.zeros(J.shape[1])],rcond=None)[0]
        info={};files=[]
        dense=Q.E.Model(np.arange(170,1600.1,.5))
        for scale in (0,.5,1,1.5):
            p=base+np.r_[scale*delta,0]
            tag='h2_'+str(scale);fn=save(tag,p);files.append(fn)
            ev,dc=Q.load(fn)
            info[tag]=dict(main=p.tolist(),shift_Hz=(peaks(p)-f0).tolist(),
                worst_dB=float(max(Q.E.db(ev(dense)[1],dense.gt))),
                dc_ratio=[float((A.R.mp(q)+dc(q))/(A.R.mp(q)+A.R.trumpet(q))) for q in np.arange(1,6)*.0001])
        names=A.P.prepare(files)[1:]
        with get_context('fork').Pool(7) as pool:
            for tag,n in zip(info,names):
                rows=pool.map(trial,[(n,*k) for k,v in hits])
                good=[r[0]=='target' and abs(1200*np.log2(r[1]/v[1]))<=10 for r,(k,v) in zip(rows,hits)]
                info[tag].update(scores=[int(sum(ok for ok,(k,v) in zip(good,hits) if k[0]==i)) for i in range(2,9)],rows=rows)
    print(json.dumps(dict(base_Hz=f0.tolist(),sensitivity=J.tolist(),results=info),allow_nan=False))
