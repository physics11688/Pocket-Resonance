from r8_branch import *
def fit():
    f=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    z=L.impedance('trumpet',f)
    x0=np.array(models['R8']['main'][:14])
    a=models['R9']=copy.deepcopy(models['R8'])
    t=np.array(list(a['termination'].values()))
    def loss(x):
        a['main'][:14]=x.tolist()
        e=response(('R9',144,2.2),f)[0]/z-1
        dc=[(C.dc(np.array(a['main']),t,q)-C.R.trumpet(q))/(C.R.mp(q)+C.R.trumpet(q)) for q in (.0002,.0003,.0004,.0005)]
        return np.r_[e.real,e.imag,12*np.maximum(0,np.array(dc)-.035)]
    x=x0.copy()
    for _ in range(4):
        e=loss(x)
        J=np.stack([(loss(x+u)-e)/.01 for u in np.eye(14)*.01],1)
        x+=np.linalg.solve(J.T@J+.06*np.eye(14),-J.T@e-.06*(x-x0))
        x=np.clip(x,np.maximum(4.5,x0-.45),np.minimum(10,x0+.45))
    loss(x.round(4))
    a['termination']['absorber_d_mm']=2.2
    a['stub_section']=144
if __name__=='__main__':
    fit()
    keys=[('base',i,p,r,0) for i in (2,3,6,7,8) for p in (1750,3000) for r in (.73,.77,.81,.85)]
    sweeps=[(v,3,p,r,1) for v in ('base','narrow') for p in (1800,3200) for r in (.75,.77)]
    out=dict(keys=keys,sweeps=sweeps,geometry=models['R9'],loads={})
    for n in ('trumpet','R8','R9'):
        if n!='trumpet':
            key=(n,models[n].get('stub_section',160),models[n]['termination']['absorber_d_mm'])
            prepare(key)
            dc=F.static(models[n],n)[0]
            fl=F.LP.freqs()
            g=response(key,fl)[1]
            gt=C.E.Model(fl).gt
            loud=max(max(F.LP.rel_dBA(fl,g,gt,pm=p)) for p in (3000.,5000.))
            out['loads'][n]=[dc,float(loud),score(key)]
        with F.Pool(7) as pool:
            out[n]=pool.map(trial,[(('trumpet' if n=='trumpet' else 'branch'),*k) for k in keys+sweeps],chunksize=1)
        print(n,flush=True)
    (root/'r8_branch_test.json').write_text(json.dumps(out,allow_nan=False))
