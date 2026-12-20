"""Cold starts and continuous slurs, same 1-mass model as attack_ramps."""
from trim_range import A,Path,np,json,get_context
from attack_ramps import Z,L,TAU,math,R,pressure_lookup,ST
import sys
root=Path(__file__).resolve().parent
def start(job):
    n,i,r,p=job
    v=A.simulate(n,116.5*i*r,p)
    if v is None or v[2]>.0005:return ['invalid']
    a=ST.analyze(v[0],p,116.5*i)
    return [a['classification'],a.get('f_Hz'),a.get('sustained_90pct_s')]
def phrase(job,trace=False):
    n,r,pm,ms,order=job
    fs=L.FS
    hold=round(.32*fs); change=round(ms*.001*fs)
    freq=[];ends=[]
    targets=order
    if isinstance(r,tuple):order=[i*r[i-4] for i in targets]
    for j,i in enumerate(order):
        if j:freq.extend(np.geomspace(order[j-1],i,change,endpoint=False))
        freq.extend([i]*hold);ends.append(len(freq))
    freq=np.array(freq)*116.5*(1 if isinstance(r,tuple) else r)
    fl=freq[0];N=len(freq);n_ramp=round(.02*fs)
    dt=1/fs;correct=True
    z=Z[n];K=len(z);zr=z[1:][::-1].copy();z0=z[0]
    U=np.zeros(N+K);p=np.zeros(N);qbar=0.;max_mean=0.
    alpha=-math.expm1(-dt/TAU);dc=float(z.sum())
    wl=2*np.pi*fl;mu=1.5*300/fl;Q=5.;h0=1e-4;b=.008
    h,v=h0,0.;sq=math.sqrt(2/R.RHO)
    for i in range(N):
        wl=2*np.pi*freq[i]
        pmi=pm*min(1.,i/n_ramp)
        hist=zr@U[i+1:i+K]
        if correct:
            hist+=pressure_lookup(n,qbar)-dc*qbar
        k=b*max(h,0.)*sq;D=pmi-hist
        # stable positive root with rationalized numerator
        if k==0.:ui=0.
        else:
            x=abs(D);den=math.sqrt((z0*k)**2+4*x)+z0*k
            ui=math.copysign(2*k*x/den,D) if den>0 else 0.
        U[i+K]=ui;pi=z0*ui+hist;p[i]=pi
        qbar+=alpha*(ui-qbar);max_mean=max(max_mean,abs(qbar))
        v+=dt*((pmi-pi)/mu-wl/Q*v-wl*wl*(h-h0));h+=dt*v
        if not math.isfinite(h):
            return []
    if max_mean>.0005:return []
    if trace:return p,U[K:],ends
    order=targets
    result=[]
    for j,end in enumerate(ends):
        a=ST.analyze(p[end-hold:end],pm,116.5*order[j])
        result.append([a['classification'],a.get('f_Hz')])
    return result
if __name__=='__main__':
    names=A.P.prepare([str(root/(n+'.json')) for n in sys.argv[1:]])
    keys=[(i,r,p) for i in (4,5,6) for r in (.76,.79,.84) for p in range(500,3001,250)]
    slurs=[(r,p,ms,order) for r in (.76,.79,.84) for p in (1750,2500) for ms in (40,120) for order in ([4,5,6,5,4],[6,5,4,5,6])]
    with get_context('fork').Pool(7) as pool:
        for n in names:
            d=dict(attack=list(zip(keys,pool.map(start,[(n,*k) for k in keys]))),
                   slur=list(zip(slurs,pool.map(phrase,[(n,*k) for k in slurs])))
            )
            (root/('probe_'+Path(n).name+'.json')).write_text(json.dumps(d,allow_nan=False))
            print(Path(n).name,flush=True)
