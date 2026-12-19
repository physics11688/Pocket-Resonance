"""Selected nonlinear time-domain checks of linear-onset screen.
Uses existing DC-corrected one-mass solver and 1D acoustics; its truncated
FFT response and mean-flow correction remain limitations, not 3D validation.
No imposed periodic forcing. Pressure ramp provides a small transient.
Run after slotting_onset.py --out <path>:
  OPENBLAS_NUM_THREADS=1 python sim/review/slotting_transient.py <path>
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
from scipy.signal import correlate, find_peaks
import slotting_onset as S
import resistance_lip_check as LC

FS = LC.L.FS

def prepare():
    ff = np.fft.rfftfreq(LC.L.NFFT, 1/FS)
    ff[0] = .5
    z, dc = S.curves(ff)
    for n in z:
        LC.Z[n] = np.fft.irfft(z[n], LC.L.NFFT)[:LC.L.NFFT//2]
        LC.pt[n] = dc[n]


def analyze(p, pm, target):
    # Require periodic correlation, above numerical amplitude threshold and
    # persistent energy in both halves of the tail, not a single attack spike.
    tail = p[-int(.15*FS):]
    a = tail-tail.mean()
    rms = float(np.std(a))
    rms2 = [float(np.std(t)) for t in np.array_split(a,2)]
    threshold = .02*pm
    if min(rms2)<threshold:
        return dict(classification="no_sustained_tone", ac_rms_Pa=rms)
    c = correlate(a,a,mode="full",method="fft")[len(a)-1:]
    c = c / (len(a)-np.arange(len(a)))
    c /= max(c[0],1e-20)
    lo, hi = int(FS/3400), int(FS/60)
    pk = find_peaks(c[lo:hi])[0]+lo
    if not len(pk) or max(c[pk])<.6:
        return dict(classification="nonperiodic", ac_rms_Pa=rms)
    lag = min(pk[c[pk]>=max(.6,.9*max(c[pk]))])
    den = c[lag-1]-2*c[lag]+c[lag+1]
    offset = .5*(c[lag-1]-c[lag+1])/den if abs(den)>1e-10 else 0.
    freq = FS/(lag+np.clip(offset,-.5,.5))
    # refine with nearby spectral peak, not the target frequency.
    spec = abs(np.fft.rfft(a*np.hanning(len(a)),n=8*len(a)))
    ff = np.fft.rfftfreq(8*len(a),1/FS)
    ix = np.flatnonzero(abs(ff/freq-1)<.04)
    if len(ix): freq = float(ff[ix[np.argmax(spec[ix])]])
    cents = 1200*np.log2(freq/target)
    length,hop = int(.010*FS),int(.005*FS)
    env = np.array([np.std(p[i:i+length]) for i in range(0,len(p)-length+1,hop)])
    hit = np.flatnonzero(np.convolve((env>=.9*rms).astype(int),np.ones(5,dtype=int),"valid")==5)
    t90 = float(hit[0]*hop/FS) if len(hit) else None
    return dict(classification="target" if abs(cents)<=S.MODE_TOL_CENT else "off_target",
                ac_rms_Pa=rms, f_Hz=freq, cents=float(cents),
                sustained_90pct_s=t90, tail_correlation=float(c[lag]))


def job(x):
    r, scale = x
    pm = r["first"]["mouth_Pa"]*scale
    result = LC.simulate(r["name"], r["lip_frequency_Hz"], pm, True,T=.8)
    out = dict(name=r["name"],partial=r["partial"],lip_ratio=r["lip_ratio"],
               reference_Hz=r["reference_Hz"],neutral_mouth_Pa=r["first"]["mouth_Pa"],
               neutral_Hz=r["first"]["f_Hz"],pressure_factor=scale,mouth_Pa=pm)
    if result is None:
        return dict(out,classification="invalid_numerical")
    p,u,mq = result
    if not np.all(np.isfinite(p)) or mq>LC.QMAX:
        return dict(out,classification="invalid_numerical_or_flow",max_mean_flow_Lps=float(mq*1000))
    return dict(out,max_mean_flow_Lps=float(mq*1000),**analyze(p,pm,r["reference_Hz"]))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("--out",type=Path,default=Path(__file__).with_name("slotting_transient_results.json"))
    p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    d=json.loads(args.input.read_text())
    # Deterministic same lip settings for selected notes; pressure relative
    # to each predicted crossing, not a claim of equal oral pressure.
    candidates=[r for r in d["rows"] if r["name"] in ("trumpet","C02","C02-NF-8x160","E2B-0.4","E2B-1.0","C04")
                and r["partial"] in (2,3,5,7) and r["lip_Q"]==5 and r["gap_mm"]==.1
                and abs(r["lip_ratio"]-.75)<1e-8 and r["first"] and r["first"]["in_domain"]]
    jobs=[(r,s) for r in candidates for s in (.8,1.2,1.6) if r["first"]["mouth_Pa"]*s<=S.MAX_PM]
    prepare()
    with mp.get_context("fork").Pool(args.workers) as pool:
        rows=list(pool.imap(job,jobs,chunksize=1))
    out=dict(status="1D + old quasi-steady DC correction, truncated FFT; no claim of measured onset",
             ramp_s=.02, simulation_s=.8, sustained_analysis_s=.15, rows=rows)
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    from collections import Counter
    print(Counter(r["classification"] for r in rows))
    for scale in (.8,1.2,1.6):
        print(scale,Counter(r["classification"] for r in rows if r["pressure_factor"]==scale))
