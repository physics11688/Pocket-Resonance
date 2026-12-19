"""Continuous lip perturbation after onset, with state and convolution history
retained. Independent of G geometry; common test for trumpet/C04/C02-NF-CAD.
1D one-mass with quasi-steady DC correction; no player claim.
"""
import argparse, math, json, multiprocessing as mp
from pathlib import Path
import numpy as np
import f02_lip_validation as F
import resistance_lip_check as LC
import slotting_transient as ST

FS=LC.L.FS
# Previously common successful starts; no model-specific pressure adjustment.
STARTS=[(2,.75,1000.),(2,.75,1500.),(2,.75,2250.),(3,.75,1500.),(3,.75,2250.),(4,.75,2250.)]
BASE=('trumpet','C04','C02-NF-CAD')
def prepare(candidates):
    f=np.fft.rfftfreq(LC.L.NFFT,1/FS);f[0]=.5
    z,dc=F.prepare(f,[])
    import g01_interferometer as G
    m=G.E.Model(f)
    for c in candidates:
        n=c['name']; x=np.array(c['parameters']); k=c['stages']; count=c['pathcount']
        z[n],_=G.network(m,x,k,count)
        dc[n]=np.array([F.S.R.mp(q)+G.dc(x,k,count,q=q) for q in F.Q])
        assert np.all(np.isfinite(z[n])) and np.all(z[n].real>0)
    for n in z:
        LC.Z[n]=np.fft.irfft(z[n],LC.L.NFFT)[:LC.L.NFFT//2]
        LC.pt[n]=dc[n]

def run(job):
    name,partial,r,pm,direction,step,hold=job
    target=F.TARGET[partial-2]; fl=target*r
    shifts=list(range(step,401,step)); shifts+=shifts[-2::-1]+[0]
    shifts=[direction*x for x in shifts]
    # 0.8 s steady setup; each change has 50 ms smooth linear-in-cent ramp,
    # followed by hold. Stiffness varies; mass and damping Q stay fixed.
    t0=int(.8*FS); nr=int(.05*FS); nh=int(hold*FS)
    cents=np.zeros(t0+len(shifts)*(nr+nh)); start=0
    for i,end in enumerate(shifts):
        j=t0+i*(nr+nh)
        cents[j:j+nr]=np.linspace(start,end,nr,endpoint=False)
        cents[j+nr:j+nr+nh]=end;start=end
    w=2*np.pi*fl*2**(cents/1200)
    z=LC.Z[name];K=len(z);zr=z[1:][::-1].copy();z0=z[0]
    dt=1/FS;U=np.zeros(len(w)+K);p=np.zeros(len(w)); qbar=0.;max_mean=0.
    alpha=-math.expm1(-dt/LC.TAU);dc=float(z.sum())
    mu=1.5*300/fl;Q=5.;h0=1e-4;b=.008
    h,v=h0,0.;sq=math.sqrt(2/LC.R.RHO)
    for i,wl in enumerate(w):
        pmi=pm*min(1.,i/(.02*FS))
        hist=zr@U[i+1:i+K]+LC.pressure_lookup(name,qbar)-dc*qbar
        k=b*max(h,0.)*sq;D=pmi-hist
        if k==0.:ui=0.
        else:
            x=abs(D);den=math.sqrt((z0*k)**2+4*x)+z0*k
            ui=math.copysign(2*k*x/den,D) if den>0 else 0.
        U[i+K]=ui;pi=z0*ui+hist;p[i]=pi
        qbar+=alpha*(ui-qbar);max_mean=max(max_mean,abs(qbar))
        v+=dt*((pmi-pi)/mu-wl/Q*v-wl*wl*(h-h0));h+=dt*v
        if not math.isfinite(h):return dict(name=name,partial=partial,pm=pm,direction=direction,valid=False,reason='numerical')
    row=dict(name=name,partial=partial,lip_ratio=r,pm=pm,direction=direction,max_mean_Lps=float(max_mean*1000))
    if max_mean>LC.QMAX:return dict(row,valid=False,reason='flow')
    init=ST.analyze(p[:t0],pm,target)
    if init['classification']!='target':return dict(row,valid=False,reason='no initial target',initial=init)
    f0=init['f_Hz']; rows=[]
    lo=np.sqrt(target*(F.TARGET[partial-3] if partial>2 else target/2))
    hi=np.sqrt(target*F.TARGET[partial-1])
    for i,shift in enumerate(shifts):
        j=t0+i*(nr+nh);rr=ST.analyze(p[j:j+nr+nh],pm,target)
        freq=rr.get('f_Hz');delta=None if freq is None else 1200*np.log2(freq/f0)
        rows.append(dict(shift_cent=shift,f_Hz=freq,delta_from_initial_cent=delta,classification=rr['classification'],
                         same_mode=bool(freq is not None and lo<=freq<=hi),pitch_held_30cent=bool(delta is not None and abs(delta)<=30)))
    def contiguous(key):
        last=0
        for rr in rows[:len(shifts)//2]:
            if not rr[key]:break
            last=abs(rr['shift_cent'])
        return last
    return dict(row,valid=True,initial=init,retained_mode_cent=contiguous('same_mode'),retained_pitch_30cent=contiguous('pitch_held_30cent'),return_delta_cent=rows[-1]['delta_from_initial_cent'],rows=rows)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--step',type=int,default=50);a.add_argument('--hold',type=float,default=.25);a.add_argument('--workers',type=int,default=7);a.add_argument('--out',type=Path,required=True);a.add_argument('--candidates',nargs='*',type=Path,default=[]);args=a.parse_args()
    assert 400%args.step==0 and args.hold>=.15
    candidates=[json.loads(p.read_text()) for p in args.candidates]
    names=[*BASE,*[c['name'] for c in candidates]]
    prepare(candidates)
    jobs=[(n,i,r,p,d,args.step,args.hold) for n in names for i,r,p in STARTS for d in (-1,1)]
    with mp.get_context('fork').Pool(args.workers) as pool: rows=list(pool.imap(run,jobs,chunksize=1))
    # Compare only intersection of valid starts and sweep directions.
    key=lambda r:(r['partial'],r['pm'],r['direction'])
    common=set.intersection(*[{key(r) for r in rows if r['name']==n and r['valid']} for n in BASE])
    summary={}
    for n in names:
        rr=[r for r in rows if r['name']==n and r['valid'] and key(r) in common]
        summary[n]={'common_n':len(rr),'reference_common_n':len(common), 'no_initial_target':sum(r['name']==n and not r['valid'] and r.get('reason')=='no initial target' for r in rows), 'median_mode_cent':float(np.median([r['retained_mode_cent'] for r in rr])) if rr else None,
                    'median_pitch_30cent':float(np.median([r['retained_pitch_30cent'] for r in rr])) if rr else None,
                    'rows':[{k:r[k] for k in ('partial','pm','direction','retained_mode_cent','retained_pitch_30cent','return_delta_cent')} for r in rr]}
    out=dict(status='1D screening, fixed initial mass; not human playability',step_cent=args.step,hold_s=args.hold,common_valid=len(common),summary=summary,rows=rows)
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    print(json.dumps(summary,indent=1))
