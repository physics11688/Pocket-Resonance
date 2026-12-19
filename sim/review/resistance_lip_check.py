"""Independent DC-aware lip-model sensitivity check.
1D acoustic impedance (not a direct 3D lip coupling); same 1-mass lip valve as
lip_sim.py; low-frequency correction only, to distinguish p_mean from p_AC.
No safety or performance claim. Existing lip_sim.py untouched.
"""
from pathlib import Path
import json,sys,math,argparse
import multiprocessing as mp
import numpy as np
import resistance_check as R
import lip_sim as L
HERE=Path(__file__).resolve().parent
# correction applied to slowly varying mean flow. A numerical separation, not
# measured transient fluid model. For signed flow assume odd pressure loss.
TAU=.025
QMAX=.0005
qtab=np.linspace(0,QMAX,501)
Z={}; pt={}
def prepare():
    for n in ('trumpet','C02'):
        z=L.impulse(n).copy()
        Z[n]=z
        pt[n]=np.array([R.mp(q)+(R.trumpet(q) if n=='trumpet' else R.total(q,'nominal')) for q in qtab])
def pressure_lookup(n,q):
    # out-of-range evaluation is marked invalid; do not silently hard-cap.
    a=abs(q)
    if a>QMAX:
        v=pt[n][-1]+(a-QMAX)*(pt[n][-1]-pt[n][-2])/(qtab[-1]-qtab[-2])
    else:
        k=min(int(a/QMAX*(len(qtab)-1)),len(qtab)-2)
        frac=a/QMAX*(len(qtab)-1)-k
        v=pt[n][k]*(1-frac)+pt[n][k+1]*frac
    return math.copysign(v,q)
def simulate(n,fl,pm,correct=True,T=.55):
    z=Z[n];K=len(z);zr=z[1:][::-1].copy();z0=z[0]
    dt=1/L.FS;N=int(T*L.FS);n_ramp=int(.02*L.FS)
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
def job(a):
    n,i,ratio,pm,correct=a
    tgt=116.5*i
    result=simulate(n,tgt*ratio,pm,correct)
    row=dict(name=n,partial=i,lip_ratio=ratio,mouth_pressure_Pa=pm,dc_corrected=correct)
    if result is None:return dict(row,ok=False,valid=False)
    p,u,max_mean=result;f,r,t=L.analyse(p,pm);cent=float(1200*np.log2(f/tgt)) if f>0 else None
    n_tail=int(.15*L.FS)
    if f>0:
        # Average integer estimated periods to reduce AC leakage into DC.
        n_tail=int(round(max(1,int(.15*f))*L.FS/f))
    tail=slice(-n_tail,None);q=float(u[tail].mean())
    row.update(ok=cent is not None and abs(cent)<100,valid=max_mean<=QMAX,
               f_Hz=float(f),cents=cent,mean_flow_Lps=q*1e3,
               mean_cup_pressure_Pa=float(p[tail].mean()),ac_cup_rms_Pa=float(r),
               lip_mean_pressure_difference_Pa=float(pm-p[tail].mean()),
               estimated_steady_drop_Pa=pressure_lookup(n,q),
               max_filtered_flow_Lps=float(max_mean*1e3))
    return row
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    prepare()
    jobs=[(n,i,r,p,c) for n in Z for i in range(2,9) for r in (.67,.72,.77)
          for p in (750.,1500.,3000.,6000.) for c in (False,True)]
    if args.workers==1:rows=list(map(job,jobs))
    else:
        with mp.get_context('fork').Pool(args.workers) as pool:rows=list(pool.imap(job,jobs,chunksize=4))
    summary={}
    for n in Z:
        summary[n]={}
        for c in (False,True):
            sel=[r for r in rows if r['name']==n and r['dc_corrected']==c and r['valid']]
            ss=[]
            for i in range(2,9):
                cand=[r for r in sel if r['partial']==i and r['ok']]
                ss.append(dict(partial=i,success=len(cand),lowest_tested_successful_Pa=min([r['mouth_pressure_Pa'] for r in cand],default=None)))
            summary[n][str(c)]=ss
    # Compare same lip/pm when both yield intended pitch and stay in model domain.
    pairs={}
    for r in rows:
        if r['valid'] and r['ok'] and r['dc_corrected']:
            pairs.setdefault((r['partial'],r['lip_ratio'],r['mouth_pressure_Pa']),{})[r['name']]=r
    both=[v for v in pairs.values() if len(v)==2]
    out=dict(status='1D acoustic + quasi-steady pressure correction; not 3D coupled and not measured',
             tau_s=TAU,valid_filtered_flow_max_Lps=QMAX*1000,raw_impulse_DC_Pa_s_m3={n:float(z.sum()) for n,z in Z.items()},
             samples=len(rows),summary=summary,matched_corrected=both,rows=rows)
    (HERE/'resistance_lip_check.json').write_text(json.dumps(out,indent=1)+'\n')
    print(json.dumps(summary,indent=1))
    print('valid matches',len(both),'invalid',sum(not r['valid'] for r in rows),flush=True)
if __name__=='__main__':main()
