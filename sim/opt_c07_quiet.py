"""C07: C06 feel + low resistance, and REALLY quiet (whole audible band).

loudness_a.py showed that 80-100 % of the A-weighted sound leaving C04/C06
comes from >1 kHz harmonics leaking through narrow tube/chamber resonances
(bleed half-wave ~1 kHz, outlet half-waves, chamber longitudinal modes); the
old quietness target only looked at the 7 fundamentals.
C07 termination (no foam, nothing lossy to guess):
  closed end -> bleed -> chamber 1 -> connector tube -> chamber 2 -> outlet -> air
Objective = C04 terms (same-f complex Z vs trumpet at 7 partials, reflection
error near peaks / 1-3.4 kHz) + mean-flow loss <= DC_CAP + outlet/bell flow
ratio over 170-6000 Hz: every frequency <= LEAK_MAX dB, power mean per band
<= LEAK_MEAN dB (the device's A-weighted output tracks this ratio because the
trumpet's own spectrum is used as reference), + total chamber volume <= V_TOT.
1D (plane waves; chamber cross modes above ~3 kHz not modelled), computed only.
Usage: OPENBLAS_NUM_THREADS=1 START=c06_try_b.json python3 sim/opt_c07_quiet.py
-> sim/results/c07_quiet.json (OUT=...)"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import opt_c04_feel as C
B, E, A, O = C.B, C.E, C.A, C.O
N, FLOW = C.N, C.FLOW
DC_CAP = float(os.environ.get("DC_CAP", 45.0))
LEAK_MAX = float(os.environ.get("LEAK_MAX", -35.0))
LEAK_MEAN = float(os.environ.get("LEAK_MEAN", -48.0))
V_TOT = float(os.environ.get("V_TOT", 360.0))
CH_R1 = float(os.environ.get("CH_R1", 30.0)); CH_R2 = float(os.environ.get("CH_R2", 30.0))
START = os.environ.get("START", "c06_try_b.json")
OUTFILE = os.environ.get("OUT", "c07_quiet.json")
NAMES = ["bleed_d_mm", "bleed_L_mm", "chamber1_cc", "conn_d_mm", "conn_L_mm", "chamber2_cc", "outlet_d_mm", "outlet_L_mm"]


def term_chain(w, t):
    bd, bL, V1, cd, cL, V2, od, oL = t
    seq = [E.pipe(w, bd, bL, FLOW, 2), E.chamber(w, V1, CH_R1), E.pipe(w, cd, cL, FLOW, 2), E.chamber(w, V2, CH_R2)]
    a = od * .0005
    seq += [A.cyl(w, a, (oL + .6 * od * .5) * .001), A.series_R(1.5 * A.RHO * FLOW / (np.pi * a * a) ** 2)]
    return A.chain(seq), a


def evaluate(m, p, t, n=110):
    T, a = term_chain(m.w, t)
    z, u = A.zin_and_uout(A.mm(B.matrix(m, p, n=n), T), A.z_rad(m.w, a))
    return z, abs(u * z)


def dc(p, t, q=FLOW, stress=False):
    rough, mult, kf = (1e-4, 2, 1.5) if stress else (0., 1, 1.)
    def drop(d, l, k):
        s = np.pi * (d * .0005) ** 2; v = q / s; re = A.RHO * v * d * .001 / A.ETA
        return (mult * O._darcy(re, rough / (d * .001)) * l / d + k * kf) * A.RHO * v * v / 2
    return B.friction(p, q, rough, mult) + drop(t[0], t[1], 2) + drop(t[3], t[4], 2) + drop(t[6], t[7], 1.5)


def leak_stats(f, d):
    out = {}
    for lo, hi in ((170, 1000), (1000, 2000), (2000, 4000), (4000, 6000)):
        s = (f >= lo) & (f < hi)
        out[f"{lo}-{hi}"] = dict(mean=float(10 * np.log10(np.mean(10 ** (d[s] / 10)))), max=float(d[s].max()), at=float(f[s][np.argmax(d[s])]))
    return out


if __name__ == "__main__":
    dense = E.Model(np.arange(100., 6000.01, 1.), n=140)
    pi = find_peaks(abs(dense.zt[dense.f < 3700]))[0]
    peaks = np.array([dense.f[pi[np.argmin(abs(dense.f[pi] - t))]] for t in E.TARGET])
    f = np.unique(np.r_[np.arange(170, 6001, 5.), peaks, np.ravel(peaks[:, None] + np.array([-10, -5., 5., 10.])[None, :])])
    m = E.Model(f, n=140); idx = np.searchsorted(f, peaks)
    near = np.min(abs(f[:, None] - peaks), axis=1) <= 10
    high = (f > 1000) & (f <= 3400); low = f <= 1000
    bands = [(f >= lo) & (f < hi) for lo, hi in ((400, 1000), (1000, 2000), (2000, 4000), (4000, 6001))]
    scale = np.maximum(1e6, abs(m.zt))
    st = json.load(open(os.path.join(HERE, "results", START)))
    tt = list(st["termination"].values())
    if len(tt) == 5:   # from C04/C06: split the chamber in two
        bd, bL, V, od, oL = tt
        tt = [bd, bL, V * .5, od, 120., V * .5, od, oL]
    x0 = np.r_[st["main"], tt]
    lo = np.r_[np.full(N, 3.6), 1.25, 5.0, 100, 40, 6.0, 40, 40, 6.0, 60]
    hi = np.r_[np.full(N, 10.), 1.50, 12., 320, 300, 16., 320, 300, 16., 320]

    def error(x):
        p, t = x[:N + 1], x[N + 1:]
        z, g = evaluate(m, p, t)
        r = z[idx] / m.zt[idx]; d = E.db(g, m.gt)
        er = (z - scale) / (z + scale) - (m.zt - scale) / (m.zt + scale)
        leak = [max(10 * np.log10(np.mean(10 ** (d[s] / 10))) - LEAK_MEAN, 0) for s in bands]
        return np.r_[4 * np.log(abs(r)), 5 * np.angle(r), .9 * er[near].real, .9 * er[near].imag,
                     .4 * er[high].real, .4 * er[high].imag, .36 * er[low].real, .36 * er[low].imag,
                     .3 * np.maximum(d[idx] - (LEAK_MEAN + 5), 0),
                     .02 * np.maximum(d[f >= 400] - LEAK_MAX, 0), .3 * np.array(leak),
                     .16 * np.diff(p[:-1], 2), .2 * max(dc(p, t) - DC_CAP, 0),
                     .05 * max(t[2] + t[5] - V_TOT, 0)]

    fit = least_squares(error, np.clip(x0, lo + 1e-8, hi - 1e-8), bounds=(lo, hi), max_nfev=int(os.environ.get("NFEV", 150)),
                        x_scale="jac", ftol=2e-6, xtol=2e-6, verbose=1)
    x = fit.x; p, t = x[:N + 1], x[N + 1:]
    z, g = evaluate(dense, p, t, n=160)
    i = [np.argmin(abs(dense.f - q)) for q in peaks]
    r = z[i] / dense.zt[i]; d = E.db(g, dense.gt)
    res = dict(status="1D computed only; not printed/measured", main=p.tolist(), termination=dict(zip(NAMES, t.tolist())),
               chamber_r_mm=[CH_R1, CH_R2], dc_Pa=dc(p, t), stress_dc_Pa=dc(p, t, stress=True),
               same_f_ratio=np.abs(r).tolist(), phase_deg=np.angle(r, deg=True).tolist(),
               target_transfer_dB=d[i].tolist(), leak=leak_stats(dense.f, d),
               main_cc=float(B.vol(p)), chambers_cc=float(t[2] + t[5]),
               settings=dict(DC_CAP=DC_CAP, LEAK_MAX=LEAK_MAX, LEAK_MEAN=LEAK_MEAN, V_TOT=V_TOT, START=START))
    json.dump(res, open(os.path.join(HERE, "results", OUTFILE), "w"), indent=1)
    print(json.dumps({k: (np.round(v, 2).tolist() if isinstance(v, (list, float)) else v) for k, v in res.items() if k != "main"}, indent=0))


def load(fname):
    """(evaluate(m) -> (Z, |Uout/Uin|), dc(q) -> Pa) for any C04/C06/C07 result file."""
    r = json.load(open(os.path.join(HERE, "results", fname)))
    if r.get("model") == "trumpet_ref":   # the reference trumpet itself (metric ceiling under the same warps)
        _c = os.getcwd(); os.chdir(os.path.join(HERE, "review")); import resistance_check as RC; os.chdir(_c)
        return (lambda m: (m.zt, m.gt)), (lambda q: RC.trumpet(q))
    if r.get("model") == "tv2":  # plan T bundle version (tv2.py)
        import tv2; return tv2.load(r)
    if r.get("model") == "tv":   # plan T: short branched bore + small absorbing cavity (tv.py)
        import tv
        return tv.load(r)
    if r.get("model") == "bellbox":   # plan A: small bell into an absorbing box (bellbox.py)
        import bellbox
        return bellbox.load(r)
    p = np.array(r["main"]); t = np.array(list(r["termination"].values()))
    if r.get("model") == "c08":
        import opt_c08_lowres as C8
        r1, r2 = r.get("chamber_r_mm", [30., 30.])
        def ev8(m):
            # chamber radius is a module global in opt_c08_lowres (env CH_R at
            # optimisation time); it MUST be restored from the result file.
            # Bug until 2026-12-20: it was left at the default 30 mm, so every
            # evaluation of C08 results with CH_R != 30 used a wrong geometry.
            old = (C8.CH_R1, C8.CH_R2)
            C8.CH_R1, C8.CH_R2 = r1, r2
            try:
                return C8.evaluate(m, p, t, n=160)
            finally:
                C8.CH_R1, C8.CH_R2 = old
        return ev8, (lambda q: C8.dc(p, t, q))
    if len(t) == 8:
        r1, r2 = r.get("chamber_r_mm", [30., 30.])
        def ev(m):
            global CH_R1, CH_R2
            CH_R1, CH_R2 = r1, r2
            return evaluate(m, p, t, n=160)
        return ev, (lambda q: dc(p, t, q))
    def ev(m):
        C.CH_R = r.get("chamber_r_mm", 21.0)
        try:
            return C.evaluate(m, p, t, n=160)
        finally:
            C.CH_R = 21.0
    return ev, (lambda q: C.dc(p, t, q))
