from r15_fit import *
from r15_noise import noise
a=json.loads((root/'r15_fit.json').read_text())[4]['model']
a['termination']['outlet_L_mm']+=8
b=json.loads((root.parent/'results/c22.json').read_text())
def mix(w):
    m={k:copy.deepcopy(b[k]) for k in ('main','termination','model','chamber_r_mm')}
    m['main']=((1-w)*np.array(b['main'])+w*np.array(a['main'])).tolist()
    return m
models={'C22':mix(0),'R16A':mix(.5),'R16B':mix(1),'R15B':a}
models={"R16C":mix(.85)}
models["R16C"]["termination"]["bleed_d_mm"]+=.25
def retune(m):
    g=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    h=g.copy()
    h[:5]+=3.6
    target=response(h,m)[0]
    v0=np.array(m['main'][:14])
    v=v0.copy()
    def drag(u):
        r=np.interp(np.arange(240)/240,np.linspace(0,1,16),list(u)+m['main'][14:16])
        return np.mean(r**-4.8)
    def loss(u):
        m['main'][:14]=u.tolist()
        e=response(g,m)[0]/target-1
        return np.r_[e.real,e.imag,20*(drag(u)/drag(v0)-.99)]
    for _ in range(4):
        e=loss(v)
        J=np.stack([(loss(v+u)-loss(v-u))/.02 for u in .01*np.eye(14)],1)
        v+=np.linalg.solve(J.T@J+.12*np.eye(14),-J.T@e-.12*(v-v0))
        v=np.clip(v,v0-.4,v0+.4)
    loss(v.round(4))
    return m
models={'R16E':retune(models['R16C'])}
def slur(job):
    name,i,pm,r,direction=job
    fl=116.5*i*r
    fs=L.FS
    shifts=[1200*np.log2(direction/i)]
    start=round(.8*fs); ramp=round(.05*fs); block=round(.55*fs)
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
    keys=[(i,p,r) for i in (2,3,6,7,8) for p in (2250,3500) for r in (.755,.795,.835)]
    sk=[(3,p,r,i) for p in (2250,3500) for r in (.75,.79) for i in (2,4)]
    out=dict(keys=keys,slurs=sk)
    for n,m in [('trumpet',None),*models.items()]:
        if m:init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(job,[(n,*k) for k in keys])
            sl=[v['hz'] for v in pool.map(slur,[(n,*k) for k in sk])]
            h=[drift(v['hz']) for v in pool.map(loop,[(n,3,p,r,1) for p in (2250,3500) for r in (.75,.77)])]
        out[n]=dict(rows=rows,sl=sl,h=h)
        print(n,[sum(x[0]!=None and abs(x[0])<=30 for x in rows[j:j+6]) for j in range(0,30,6)],np.round(h,1),sum(all(v and abs(1200*np.log2(v/(116.5*i)))<100 for v,i in zip(pair,(3,k[-1]))) for pair,k in zip(sl,sk)),flush=True)
        (root/'r16e_compare.json').write_text(json.dumps(out,allow_nan=False))
