"""D02 vs C02 on Claude's unmodified 1-mass lip model.
Same 44.1kHz FFT and convolution, lip parameters and pressure for both.
Targeted frequency grid, not a full reproduction of lip_sensitivity.py.
"""
from pathlib import Path
import multiprocessing as mp
import json
import numpy as np
import d02_compact as D
import lip_sim as L

ROOT=Path(__file__).parent
DATA=json.loads((ROOT/'d02_compact_results.json').read_text())
X=np.array(DATA['best']['x'])
XW=np.array(next(r['x'] for r in DATA['candidates'] if r['n_branches']==0 and r['volume_limit_cc']==140))
P=116.5*np.arange(2,9)
RATIOS=(.62,.67,.72,.77,.82)

def setup(names):
    f=np.fft.rfftfreq(L.NFFT,1/L.FS);f[0]=.5
    for name in names:
        if name in ('D02','D02W'):
            z,_=D.Model(f,160).eval(X if name=='D02' else XW)
        elif name=='D03':
            import d03_muffler as M
            p=json.loads((ROOT/'d03_muffler_results.json').read_text())['best']['x']
            z,_=M.Model(f).eval(p)
        else:
            L.impulse(name);continue
        assert np.all(np.isfinite(z)) and np.all(z.real>=0)
        L._Z[name]=np.fft.irfft(z,L.NFFT)[:L.NFFT//2]

def job(a):
    nm,i,ratio,pm,Q,mu=a
    L.LIP['Ql']=Q;L.LIP['mu300']=mu
    fl=P[i]*ratio
    p,_=L.simulate(nm,fl,pm)
    f,r,t=L.analyse(p,pm)
    cent=float(1200*np.log2(f/P[i])) if f>0 else None
    return dict(name=nm,partial=i+2,lip_Hz=float(fl),pm=pm,Q=Q,mu=mu,f_Hz=float(f),rms_Pa=float(r),attack_s=float(t) if np.isfinite(t) else None,cent=cent,ok=cent is not None and abs(cent)<100)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=6);ap.add_argument('--quick',action='store_true');ap.add_argument('--names',nargs='+',default=['trumpet','C02','D02','D02W']);ap.add_argument('--out',default='d02_lip_results.json');args=ap.parse_args()
    setup(args.names)
    params=[(5.,1.5)] if args.quick else [(5.,.8),(5.,1.5),(5.,3.),(8.,1.5)]
    names=args.names
    jobs=[(n,i,r,p,Q,mu) for Q,mu in params for n in names for i in range(7) for r in RATIOS for p in (3000.,6000.)]
    rows=[];out=ROOT/args.out
    # Fork shares precomputed impulse arrays. On spawn platforms use sequential
    # mode (workers=1), avoiding a change to Claude's code.
    if args.workers==1:
        rows=list(map(job,jobs))
    else:
        with mp.get_context('fork').Pool(args.workers) as pool:
            for i,r in enumerate(pool.imap(job,jobs,chunksize=4)):
                rows.append(r)
                if (i+1)%70==0:print(i+1,'/',len(jobs),flush=True)
    s={}
    for Q,mu in params:
        k=f'Q={Q} mu={mu}';s[k]={}
        for n in names:
            rr=[]
            for i in range(7):
                cand=[a for a in rows if a['name']==n and a['partial']==i+2 and a['Q']==Q and a['mu']==mu and a['ok']]
                rr.append(dict(partial=i+2,success=len(cand),tested=2*len(RATIOS),best=min(cand,key=lambda a:abs(a['cent'])) if cand else None))
            s[k][n]=rr
            print(k,n,[r['success'] for r in rr],flush=True)
    out.write_text(json.dumps(dict(status='1-mass lip model only; targeted lip frequency and pressure grid',D02=X.tolist(),D02W=XW.tolist(),summary=s,rows=rows),indent=1)+'\n')

if __name__=='__main__':main()
