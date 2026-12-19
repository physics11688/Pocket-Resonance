"""Independent F-series comparison with actual C02-NF CAD dimensions and C04.
Same lip conditions, absolute oral pressure grid, DC-aware time model.
Linear/1D and one-mass only; NOT human-playability or safety validation.
"""
import argparse,json,multiprocessing as mp
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.interpolate import PchipInterpolator
import f01_bell_compensation as F
import slotting_onset as S
import slotting_transient as ST
import resistance_lip_check as LC
HERE=Path(__file__).resolve().parent
TARGET=S.TARGETS
Q=S.Q_GRID

def prepare(f,candidates,n=240):
    m=F.E.Model(f,n=140)
    z0,dc0=S.curves(f)
    z={k:z0[k] for k in ('trumpet','C04')}
    d={k:dc0[k] for k in z}
    # Latest C02-NF CAD, not the previous 160 mm / 100 cc nominal variant.
    spec=dict(S.NF_SPEC,out_L=.1509,ch_L=92.3e-6/(np.pi*(.042/2)**2))
    zn,u=S.NF.evaluate(spec,Tb=m.main,w=m.w)
    z['C02-NF-CAD']=zn
    common=np.array([S.R.mp(q) for q in Q])
    d['C02-NF-CAD']=common+np.array([S.NF.dc(spec,q) if q else 0. for q in Q])
    for c in candidates:
        p=np.array(c['main']);s=np.array(c['branches']).reshape(-1,3);name=c['name']; t=np.asarray(c.get("term",F.T))
        z[name],_=F.evaluate(m,p,s,n=n,term=t)
        d[name]=common+np.array([F.dc(p,s,q,junction_k=.3,term=t) for q in Q])
    for k in z:
        assert np.all(np.isfinite(z[k])) and np.all(z[k].real>0),k
        assert np.all(np.diff(d[k])>=-1e-6),k
    return z,d

def linear(candidates):
    f=np.arange(60,3400.01,.25);z,dc=prepare(f,candidates,n=240)
    ratios=np.arange(.55,1.051,.025)
    variants=[(5.,.1),(3.,.1),(8.,.1),(5.,.05),(5.,.2)]
    bounds=np.sqrt(np.r_[TARGET[0]/2,TARGET]*np.r_[TARGET,TARGET[-1]**2/TARGET[-2]])
    rows=[]
    for name,zz in z.items():
        y=1/zz; interpolants=PchipInterpolator(f,y.real),PchipInterpolator(f,y.imag)
        for i,target in enumerate(TARGET,2):
            for lq,gap in variants:
                for ratio in ratios:
                    roots=S.neutral(f,y,ratio*target,lq,gap*.001,LC.L.LIP['mu300'],dc[name],interpolants)
                    cl,first=S.classify(roots,target,bounds[i-2],bounds[i-1])
                    rows.append(dict(name=name,partial=i,lip_Q=lq,gap_mm=gap,lip_ratio=float(ratio),**{'class':cl},first=first))
    return S.summary(rows,z,ratios), {n:dict(Counter(r['class'] for r in rows if r['name']==n)) for n in z}

def transient_job(args):
    n,i,r,pm=args; f=TARGET[i-2]
    result=LC.simulate(n,f*r,pm,True,T=.8)
    row=dict(name=n,partial=i,lip_ratio=r,mouth_Pa=pm)
    if result is None:return dict(row,classification='invalid_numerical')
    p,u,mq=result
    if not np.all(np.isfinite(p)) or mq>LC.QMAX:
        return dict(row,classification='invalid_numerical_or_flow',max_mean_flow_Lps=float(mq*1000))
    return dict(row,max_mean_flow_Lps=float(mq*1000),**ST.analyze(p,pm,f))

def transient(candidates,workers):
    f=np.fft.rfftfreq(LC.L.NFFT,1/LC.L.FS);f[0]=.5
    z,dc=prepare(f,candidates,n=240)
    for n in z:
        LC.Z[n]=np.fft.irfft(z[n],LC.L.NFFT)[:LC.L.NFFT//2]
        LC.pt[n]=dc[n]
    jobs=[(n,i,r,p) for n in z for i in (2,3,4) for r in (.65,.75,.85) for p in (750.,1000.,1500.,2250.)]
    with mp.get_context('fork').Pool(workers) as pool:rows=list(pool.imap(transient_job,jobs,chunksize=2))
    # Strictly common valid flags across all candidates; invalid retained separately.
    keys={(r['partial'],r['lip_ratio'],r['mouth_Pa']) for r in rows}
    valid={n:{(r['partial'],r['lip_ratio'],r['mouth_Pa']) for r in rows if r['name']==n and not r['classification'].startswith('invalid')} for n in z}
    common=set.intersection(*valid.values())
    stats={}
    for n in z:
        rr=[r for r in rows if r['name']==n]
        cc=[r for r in rr if (r['partial'],r['lip_ratio'],r['mouth_Pa']) in common]
        stats[n]=dict(all=dict(Counter(r['classification'] for r in rr)),common=dict(Counter(r['classification'] for r in cc)),
                      common_by_partial={str(i):dict(Counter(r['classification'] for r in cc if r['partial']==i)) for i in (2,3,4)})
    return dict(common_valid=len(common),total_per_model=len(keys),stats=stats,rows=rows)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('paths',nargs='+',type=Path);ap.add_argument('--workers',type=int,default=7);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    c=[json.loads(p.read_text()) for p in args.paths]
    s,classes=linear(c)
    print('linear',classes,flush=True)
    tr=transient(c,args.workers)
    print('transient',tr['common_valid'],tr['stats'],flush=True)
    args.out.write_text(json.dumps(dict(status='1D only, design estimates',linear=s,linear_classes=classes,transient=tr),indent=1,allow_nan=False)+'\n')
