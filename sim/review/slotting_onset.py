"""Linear onset screen of lip-bore feedback; NOT nonlinear playability or 3D.
Uses the repo's one-mass outward-opening lip and nominal 1D input impedances.
No periodic external drive. Neutral roots are found via a real-frequency
admittance balance and positive local crossing growth; selected roots require
later time-domain/physical validation. Units SI, convention exp(+j*w*t).
Run: OPENBLAS_NUM_THREADS=1 python sim/review/slotting_onset.py
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from scipy.optimize import brentq
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import e05_broadband as B
import resistance_check as R
import muffler_nofoam as NF
import lip_sim as L

A = B.E.A
MAX_Q = 0.0005
MAX_PM = 6000.0   # numerical comparison domain, NOT a playing recommendation
B_LIP = L.LIP["b"]
G = B_LIP * np.sqrt(2 / A.RHO)
Q_GRID = np.linspace(0, MAX_Q, 501)
TARGETS = np.array([231.5, 353.5, 464., 584., 698.5, 802.5, 907.5])  # fixed published simulated reference peaks
MODE_TOL_CENT = 50.0  # provisional classification window, not a comfort threshold
NF_SPEC = dict(NF.BASE, out_d=.008, out_L=.160)


def curves(f):
    """Fixed nominal AC flow linearization (0.2 L/s in existing models);
    independent nonlinear mean-pressure-loss curve, common nominal MP.
    """
    m = B.E.Model(f, n=140)
    z_nf, _ = NF.evaluate(NF_SPEC, Tb=m.main, w=m.w)
    z = {"trumpet": m.zt, "C02": m.zb, "C02-NF-8x160": z_nf,
         "mouthpiece": L.impedance("mouthpiece", f),
         "resistive": L.impedance("resistive", f)}
    dc = {"trumpet": R.trumpet, "C02": lambda q: B.E.O.dc_drop(B.E.X, q),
          "C02-NF-8x160": lambda q: NF.dc(NF_SPEC, q),
          "mouthpiece": lambda q: 0.0,
          "resistive": lambda q: B.E.O.pipe_drop(q, .0025, .003, k=1.5)}
    for a in json.loads((HERE / "e05_broadband_results.json").read_text())["results"]:
        name = f"E2B-{a['weight']}"
        p = a["main"]
        z[name], _ = m.eval(B.X, "E2", main=B.matrix(m, p), side_radius_mm=16.)
        dc[name] = lambda q, p=p: B.dc(p, q)
    c04_path = HERE.parent/"results/c04_feel.json"
    if c04_path.exists():
        import opt_c04_feel as C04
        c = json.loads(c04_path.read_text())
        p = c["main"]
        t = [c["termination"][k] for k in ("bleed_d_mm","bleed_L_mm","chamber_cc","outlet_d_mm","outlet_L_mm")]
        z["C04"], _ = C04.evaluate(m,p,t,n=160)
        dc["C04"] = lambda q,p=p,t=t: C04.dc(p,t,q)
    common_mp = np.array([R.mp(q) for q in Q_GRID])
    return z, {n: common_mp + np.array([fun(q) if q else 0. for q in Q_GRID]) for n, fun in dc.items()}


def neutral(f, y, fl, qlip, h0, mu300, dc, interpolants=None):
    """At equilibrium lip gap hbar=h0+P/(mu*wl^2), P=pm-pbar.
    dU/dp_cup = -G*(hbar/(2*sqrt(P))+sqrt(P)/D), D=mu*(wl^2-w^2+j*w*wl/Q).
    Characteristic equation F(s,P)=1/Z(s)+G*(h0/(2*t)+t*H)=0,
    t=sqrt(P), H=1/(2*mu*wl^2)+1/D. Eliminate t via Im(F)=0.
    Local ds/dP=-F_P/F_s estimates direction at each neutral root.
    """
    wl = 2*np.pi*fl
    mu = mu300*300/fl
    def H(freq):
        w = 2*np.pi*freq
        return 1/(2*mu*wl*wl) + 1/(mu*(wl*wl-w*w+1j*w*wl/qlip))
    h = H(f)
    t = -y.imag/(G*h.imag)
    # Multiply real balance by t; no singularity at t=0.
    g = y.real*t + G*(h0/2 + t*t*h.real)
    yr, yi = interpolants or (PchipInterpolator(f, y.real), PchipInterpolator(f, y.imag))
    dyr, dyi = yr.derivative(), yi.derivative()
    def balance(freq, ret=False):
        hh = H(freq)
        yy = yr(freq)+1j*yi(freq)
        tt = -yy.imag/(G*hh.imag)
        return (yy, hh, tt) if ret else yy.real*tt + G*(h0/2+tt*tt*hh.real)
    roots = []
    for i in np.flatnonzero((g[:-1]*g[1:] <= 0) & ((t[:-1]>0)|(t[1:]>0))):
        rr = brentq(balance, f[i], f[i+1], xtol=1e-9)
        yy, hh, tt = balance(rr, True)
        if tt <= 0:
            continue
        p = tt*tt
        hbar = h0+p/(mu*wl*wl)
        flow = G*hbar*tt
        # s derivative is (1/j) d/dw; use interpolant and centered H derivative.
        eps = .002
        dydf = dyr(rr)+1j*dyi(rr)
        dhdf = (H(rr+eps)-H(rr-eps))/(2*eps)
        ds = (dydf+G*tt*dhdf)/(2j*np.pi)
        dp = G*(-h0/(4*tt**3)+hh/(2*tt))
        growth = float(np.real(-dp/ds)) if abs(ds)>1e-18 else 0.
        residual = float(abs(yy+G*(h0/(2*tt)+tt*hh))/max(abs(yy), 1e-16))
        if growth <= 0 or residual > 1e-6:
            continue
        # With monotonic DC drop, a lower lip pressure is also lower oral pressure
        # for fixed lip parameters. Do not extrapolate mean-flow beyond domain.
        valid = flow <= MAX_Q and p <= MAX_PM
        pm = float(p+np.interp(flow, Q_GRID, dc)) if valid else None
        roots.append(dict(f_Hz=float(rr), lip_drop_Pa=float(p), mouth_Pa=pm,
                          flow_Lps=float(flow*1000), growth_per_Pa_s=growth,
                          balance_relative_residual=residual,
                          in_domain=bool(valid and pm <= MAX_PM)))
    return sorted(roots, key=lambda x: x["lip_drop_Pa"])


def classify(roots, target, lower, upper):
    # First positive-growth neutral crossing, not guaranteed dominant nonlinear mode.
    if not roots:
        return "no_crossing", None
    r = roots[0]
    if not r["in_domain"]:
        return "outside_domain", r
    cents = float(1200*np.log2(r["f_Hz"]/target))
    r = dict(r, cents=cents)
    if lower <= r["f_Hz"] < upper:
        return ("target" if abs(cents)<=MODE_TOL_CENT else "detuned_target"), r
    return "other_mode", r


def summary(rows, configs, ratios):
    out = {}
    for name in configs:
        rr = [r for r in rows if r["name"]==name]
        ss = []
        for i in range(2, 9):
            r0 = [r for r in rr if r["partial"]==i and r["lip_Q"]==5 and r["gap_mm"]==.1]
            target = [r for r in r0 if r["class"]=="target"]
            # Largest contiguous run of sampled mechanical lip resonances whose
            # first neutral crossing is the selected note; report grid count only.
            run = best = 0
            for r in r0:
                run = run+1 if r["class"]=="target" else 0
                best = max(best, run)
            ss.append(dict(partial=i, target_count=len(target),
                           detuned_target=sum(r["class"]=="detuned_target" for r in r0),
                           same_mode_count=sum(r["class"] in ("target","detuned_target") for r in r0),
                           within_100_cent_count=sum(r["class"] in ("target","detuned_target") and abs(r["first"]["cents"])<=100 for r in r0),
                           other_mode=sum(r["class"]=="other_mode" for r in r0),
                           outside_domain=sum(r["class"]=="outside_domain" for r in r0),
                           no_crossing=sum(r["class"]=="no_crossing" for r in r0),
                           longest_contiguous_samples=best,
                           min_neutral_mouth_Pa=min((r["first"]["mouth_Pa"] for r in target), default=None)))
        out[name] = dict(nominal=ss, total_target=sum(r["class"]=="target" for r in rr),
                         total=len(rr), total_outside=sum(r["class"]=="outside_domain" for r in rr))
    return out


def run(step=.5, quick=False):
    f = np.arange(60., 3400.+step/2, step)
    z, dc = curves(f)
    for n in z:
        assert np.all(np.isfinite(z[n])) and np.all(z[n].real>0), n
        assert np.all(np.diff(dc[n])>=-1e-6), n
    ratios = np.arange(.55, 1.051, .025)
    variants = [(5.,.1)] if quick else [(5.,.1),(3.,.1),(8.,.1),(5.,.05),(5.,.2)]
    targets = TARGETS.copy()
    boundaries = np.sqrt(np.r_[targets[0]/2, targets] * np.r_[targets, targets[-1]**2/targets[-2]])
    rows = []
    for name, zz in z.items():
        y = 1/zz
        interpolants = PchipInterpolator(f, y.real), PchipInterpolator(f, y.imag)
        for i, target in enumerate(targets, 2):
            for qlip, gap in variants:
                for ratio in ratios:
                    fl = target*ratio
                    roots = neutral(f, y, fl, qlip, gap*.001, L.LIP["mu300"], dc[name], interpolants)
                    kind, first = classify(roots, target, boundaries[i-2], boundaries[i-1])
                    rows.append(dict(name=name, partial=i, reference_Hz=float(target),
                                     lip_ratio=float(ratio), lip_frequency_Hz=float(fl),
                                     lip_Q=qlip, gap_mm=gap, **{"class":kind},
                                     first=first, crossing_count=len(roots)))
        print(name, flush=True)
    s = summary(rows, z, ratios)
    return dict(status="linear small-signal nominal AC 1D; no nonlinear onset/slotting or playing validation",
                frequency_step_Hz=step, frequency_band_Hz=[float(f[0]),float(f[-1])],
                max_flow_Lps=MAX_Q*1000, max_mouth_pressure_Pa=MAX_PM,
                mode_tolerance_cents=MODE_TOL_CENT, lip_ratios=ratios.tolist(),
                targets_Hz=targets.tolist(), variants=variants, summary=s, rows=rows)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--step",type=float,default=.5)
    p.add_argument("--quick",action="store_true")
    p.add_argument("--out",type=Path,default=HERE/"slotting_onset_results.json")
    args=p.parse_args()
    out=run(args.step,args.quick)
    args.out.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    for n,s in out["summary"].items():
        print(n,s["total_target"],"/",s["total"],"nominal target counts",
              [x["target_count"] for x in s["nominal"]],"same-mode counts",
              [x["same_mode_count"] for x in s["nominal"]],"min thresholds",
              [round(x["min_neutral_mouth_Pa"]) if x["min_neutral_mouth_Pa"] is not None else None for x in s["nominal"]])
