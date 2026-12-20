"""Cup-plane wave estimates, lossless local approximation. Run on Linux."""
import sys, json
from pathlib import Path
from multiprocessing import get_context
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import playing_resistance as P
import slotting_transient as ST
import math, acoustics as A
from resistance_lip_check import Z, TAU, pressure_lookup, R, L
fs=L.FS
def simulate(n,fl,pm,correct=True,T=.55,ramp=.02):
    z=Z[n];K=len(z);zr=z[1:][::-1].copy();z0=z[0]
    dt=1/L.FS;N=int(T*L.FS);n_ramp=int(ramp*L.FS)
    U=np.zeros(N+K);p=np.zeros(N);qbar=0.;max_mean=0.
    alpha=-math.expm1(-dt/TAU);dc=float(z.sum())
    wl=2*np.pi*fl;mu=1.5*300/fl;Q=5.;h0=1e-4;b=.008
    h,v=h0,0.;sq=math.sqrt(2/R.RHO)
    for i in range(N):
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
            return None
    return p,U[K:],max_mean
def test(args):
    n,i,r,pm,ms=args
    out=simulate(n,116.5*i*r,pm,ramp=ms/1000)
    if out is None or out[2]>.0005:return None
    p,u,_=out
    if ST.analyze(p,pm,116.5*i)['classification']!='target':return None
    sl=slice(round(fs*ms/1000),round(fs*(ms+20)/1000))
    z=A.RHO*A.C/(np.pi*A.MP_SPEC['cup_r']**2)
    return [float(np.std(x[sl])) for x in (p,(p+z*u)/2,(p-z*u)/2)]+[float(np.mean(u[sl])*1000)]

if __name__=='__main__':
    names=P.prepare(['c08_try_a2.json','c08_try_g4.json'])
    keys=[(i,r,p) for i in range(2,6) for r in (.67,.72,.77,.82) for p in (1000,2000,3000)]
    ramps=[10,20,40]
    jobs=[(n,*k,t) for k in keys for t in ramps for n in names]
    with get_context('fork').Pool(7) as pool: values=pool.map(test,jobs)
    pairs=[j for j in range(len(keys)) if all(values[9*j:9*j+9])]
    assert pairs
    x=np.array([values[9*j:9*j+9] for j in pairs]).reshape(-1,3,3,4)
    print(json.dumps(dict(names=names,ramps_ms=ramps,keys=[keys[j] for j in pairs],
        fields=['cup_Pa','forward_Pa','backward_Pa','mean_Lps'],
        medians=np.median(x,axis=0).tolist(),
        paired_ratios=np.median(x/x[:,:,0:1,:],axis=0).tolist(),
        matched=x.tolist()),allow_nan=False))
