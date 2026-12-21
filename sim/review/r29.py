"""Exploratory two modal coordinates, SI units. Not calibrated to a player.
q opens the gap, x moves into cup and narrows gap by c*x.
Both modal pressure drives use differential pressure. Only axial velocity
contributes swept volume. Negative gap denotes compression, not reverse area.
"""
from r28 import *
from math import sqrt
def simulate(z,fl,pm,fs=44100,T=1.6,Q=5.,c=.3,ratio=1.55,
             area=20e-6,contact=.5,damping=.25):
    w=2*np.pi*fl
    wx=ratio*w
    mu=1.5*300/fl
    h0,b=.0001,.008
    dt=1/fs
    n=round(T*fs)
    K=len(z)
    hist=z[1:][::-1].copy()
    z0=float(z[0])
    U=np.zeros(n+K)
    data=np.empty((n,5))
    q=x=v=u=0.
    for i in range(n):
        mouth=pm*min(1.,i/round(.02*fs))
        past=hist@U[i+1:i+K]
        gap=h0+q-c*x
        k=b*max(gap,0.)*sqrt(2/L.RHO)
        sweep=area*u
        # Solve instantaneous Bernoulli flow against direct FIR term.
        D=mouth-past-z0*sweep
        jet=k*(sqrt((z0*k)**2+4*abs(D))-z0*k)*.5
        if D<0: jet=-jet
        U[i+K]=jet+sweep
        p=past+z0*U[i+K]
        data[i]=p,gap,jet,sweep,x
        # Unilateral compression spring and closing-only dashpot.
        force=0.
        if gap<0:
            force=-contact*w*w*gap-damping*w*min(v-c*u,0.)
        drive=(mouth-p)/mu
        v+=dt*(drive-w/Q*v-w*w*q+force)
        u+=dt*(drive/2-wx/3*u-wx*wx*x-c*force/2)
        q+=dt*v
        x+=dt*u
    assert np.isfinite(data).all()
    return data
modes={'legacy':dict(c=0,area=0,contact=0,damping=0),
       'contact':dict(c=0,area=0),'dual':dict(area=0),'full':{}}
def trial(job):
    n,i,p,r,mode,Q=job
    data=simulate(L.impulse(n),116.5*i*r,p,Q=Q,**modes[mode])
    x=data[:,0]
    tail=data[-6615:]
    if mode=='legacy' and i==3:
        np.testing.assert_allclose(x,L.simulate(n,116.5*i*r,p,T=1.6)[0],atol=1e-5,rtol=1e-6)
    win=np.hanning(2646)
    hz=np.fft.rfftfreq(8192,1/L.FS)
    band=np.flatnonzero((hz>100)&(hz<1250))
    obs=[]
    for a in range(0,len(x)-len(win)+1,441):
        w=x[a:a+len(win)]
        sp=abs(np.fft.rfft((w-w.mean())*win,8192))
        peak=hz[band[sp[band].argmax()]]
        obs.append(w.std()>=100 and abs(1200*np.log2(peak/(116.5*i)))<=80)
    # start of final uninterrupted region, at least 100 ms of frame centres
    j=len(obs)-int(np.cumprod(obs[::-1]).sum())
    hz0,rms,_=L.analyse(x,p)
    return [j*10+30 if len(obs)-j>=11 else None,round(float(1200*np.log2(hz0/(116.5*i))),2) if hz0 and rms>=50 else None,round(float(tail[:,3].std()*1e6),3),round(float((tail[:,1]<0).mean()),4)]
if __name__=='__main__':
    init('F',modelsF['F'])
    L.impulse('trumpet')
    cases=[(i,2275,.811) for i in PRIMARY]+[(8,3625,.869),(4,3375,.851)]
    jobs=[(n,*k,m,q) for m in modes for q in ((5,4,6) if m=='full' else (5,)) for n in ('trumpet','F') for k in cases]
    with get_context('fork').Pool(7) as pool:
        out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    (root/'r29.json').write_text(json.dumps(out))
