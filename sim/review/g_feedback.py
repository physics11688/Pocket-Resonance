"""Same model as register_map. Preserve pressure history and lip state throughout."""
from low_pair import F,root,json,prep,np
L=F.L
def loop(job):
    name,i,pm,r,direction=job
    fl=116.5*i*r
    fs=L.FS
    shifts=[direction*s for s in (100,200,300,400,500,600,500,400,300,200,100,0)]
    start=round(.8*fs); ramp=round(.05*fs); block=round(.21*fs)
    cents=np.zeros(start+block*len(shifts))
    prev=0
    for j,s in enumerate(shifts):
        k=start+block*j
        cents[k:k+ramp]=np.linspace(prev,s,ramp,endpoint=False)
        cents[k+ramp:k+block]=s
        prev=s
    omega=2*np.pi*fl*2**(cents/1200)
    z=L.impulse(name); K=len(z);zr=z[1:][::-1].copy();z0=z[0]
    U=np.zeros(len(cents)+K);p=np.zeros(len(cents))
    dt=1/fs;nr=int(.02*fs)
    mu=L.LIP['mu300']*300/fl
    Ql,h0,b=[L.LIP[x] for x in ('Ql','h0','b')]
    h,v=h0,0.;sq=np.sqrt(2/L.RHO)
    for j,wl in enumerate(omega):
        pmi=pm*min(1.,j/nr)
        hist=zr@U[j+1:j+K]
        k=b*max(h,0.)*sq;D=pmi-hist
        x=(-z0*k+np.sqrt((z0*k)**2+4*abs(D)))/2
        ui=k*x if D>=0 else -k*x
        U[j+K]=ui
        p[j]=z0*ui+hist
        v+=dt*((pmi-p[j])/mu-wl/Ql*v-wl*wl*(h-h0))
        h+=v*dt
    assert np.isfinite(p).all()
    flow=U[K:]
    def feedback(a,b):
        return [float(p[a:b].std()),float(flow[a:b].mean()*1000)]
    out=[]
    for end in range(start,len(p)+1,block):
        f,rms,_=L.analyse(p[end-round(.15*fs):end],pm)
        out.append(float(f) if f and rms>=50 else None)
    return dict(hz=out,early=feedback(882,1764),late=feedback(start-6615,start))
if __name__=='__main__':
    ds={'DA23':json.loads((root/'DA23.json').read_text()),'C16':json.loads((root.parent/'results/pmc_c13.json').read_text())}
    trial=json.loads(json.dumps(ds['DA23']))
    for j,delta in [(2,-.45),(7,-.55),(10,.5),(12,-.6)]:
        trial['main'][j]+=delta
    ds['GF1']=trial
    trial2=json.loads(json.dumps(ds['DA23']))
    delta=[.31,-.103,-.345,-.335,.057,.108,-.081,-.002,-.092,.131,.326,.024,-.183,-.254]
    for j,x in enumerate(delta):
        trial2['main'][j]+=x
    ds['GF2']=trial2
    with F.Pool(3) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    keys=[(i,p,r,d) for i in (2,3) for p in (1500,2500,3500) for r in (.74,.78,.82) for d in (-1,1)]
    data=dict(keys=keys,GF1_geometry=trial,GF2_geometry=trial2,units=['AC Pa RMS','mean L/s'],peaks_Hz_MPa_s_m3={})
    for n in ('trumpet',*ds):
        peaks=[]
        for target in (233,349.5,466,582.5,699):
            f=np.arange(target-35,target+35,.05)
            z=abs(L.impedance(n,f) if n=='trumpet' else F.EV.z_of(F._file(ds[n],n),f))
            peaks.append([round(float(f[z.argmax()]),2),round(float(z.max()/1e6),2)])
        data['peaks_Hz_MPa_s_m3'][n]=peaks
        print(n,peaks,flush=True)
    with F.Pool(7) as pool:
        for n in ('trumpet',*ds):
            data[n]=pool.map(loop,[(n,*k) for k in keys],chunksize=1)
            print(n,flush=True)
    (root/'g_feedback.json').write_text(json.dumps(data,allow_nan=False))
