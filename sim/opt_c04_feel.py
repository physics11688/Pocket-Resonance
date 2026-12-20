"""C04: playing-feel first (owner, 2026-12-20: 吹き心地は死ぬほど重要; no foam).

Main bore (16-point radius profile + length, started from ChatGPT's E2B-0.4)
is co-optimised with the SIMPLEST foam-free termination:
  closed end -> bleed tube -> one chamber (r 21 mm) -> one long outlet tube -> air
(no side branches, no foam: nothing whose loss has to be guessed).
Objective (same terms as ChatGPT's sim/review/e05_broadband.py, which is only
imported, never changed): same-frequency complex input impedance vs the
reference trumpet (amplitude + phase at the 7 partials, reflection error near
peaks and 1-3.4 kHz), mean-flow loss <= 150 Pa at 0.2 L/s, outlet transfer at
the 7 partials <= -35 dB (equal input volume velocity, vs trumpet).
1D, computed only.  Usage: OPENBLAS_NUM_THREADS=1 python3 sim/opt_c04_feel.py
-> sim/results/c04_feel.json"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "review"))
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import e05_broadband as B
os.chdir(_cwd)
E = B.E; A = E.A; O = E.O
FLOW = 2e-4
N = 16
E2B = json.load(open(os.path.join(HERE, "review/e05_broadband_results.json")))["results"][0]["main"]
DC_CAP, QUIET = float(os.environ.get("DC_CAP", 150.0)), -35.0
# C06 (low static resistance, 2026-12-20): bigger chamber allows a wider bleed
# at the same low-pass corner.  Defaults = C04 as published.
CH_R = float(os.environ.get("CH_R", 21.0))          # chamber radius mm (1D cylinder)
W_DC = float(os.environ.get("W_DC", 0.07))
TERM_HI = [float(v) for v in os.environ.get("TERM_HI", "7.0,260,130,10.0,220").split(",")]
# C05 (bell-like low end): also fit the trumpet's complex Z below the lowest
# partial (trumpet: one strong ~80 Hz resonance, nothing in 100-200 Hz), where
# the closed pipe keeps its own fundamental (~135-150 Hz) close to the lip
# frequency used for C4.  F_LO=60 enables it; default 170 = C04 as published.
F_LO = float(os.environ.get("F_LO", 170))
W_LO = float(os.environ.get("W_LO", 0.6))
START = os.environ.get("START")
OUTFILE = os.environ.get("OUT", "c04_feel.json")


def term_chain(w, t):
    """t = [bleed d mm, bleed L mm, chamber cc, outlet d mm, outlet L mm]."""
    bd, bL, V, od, oL = t
    seq = [E.pipe(w, bd, bL, FLOW, 2), E.chamber(w, V, CH_R)]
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
    return B.friction(p, q, rough, mult) + drop(t[0], t[1], 2) + drop(t[3], t[4], 1.5)


def setup(f):
    m = E.Model(f, n=140)
    return m


if __name__ == "__main__":
    dense = setup(np.arange(100., 3700.01, .5))
    pi = find_peaks(abs(dense.zt))[0]
    peaks = np.array([dense.f[pi[np.argmin(abs(dense.f[pi] - t))]] for t in E.TARGET])
    f = np.unique(np.r_[np.arange(F_LO, 3401, 6.) if F_LO < 170 else np.arange(170, 3401, 6.), peaks, np.ravel(peaks[:, None] + np.array([-10, -5., 5., 10.])[None, :])])
    m = setup(f); idx = np.searchsorted(f, peaks)
    near = np.min(abs(f[:, None] - peaks), axis=1) <= 10
    high = f > 1000; sub = f < 170; low = ~high & ~sub; band = (f <= 1600) & ~sub
    scale = np.maximum(1e6, abs(m.zt))
    t0 = np.array([4.91, 162.4, 100.0, 8.0, 160.0])
    P0 = np.array(E2B)
    x0 = np.r_[P0, t0]
    if START:
        st = json.load(open(os.path.join(HERE, "results", START)))
        x0 = np.r_[st["main"], list(st["termination"].values())]
    lo = np.r_[np.full(N, 3.6), 1.25, 3.5, 60, 40, 5.0, 60]
    hi = np.r_[np.full(N, 10.), 1.50, TERM_HI]

    def error(x):
        p, t = x[:N + 1], x[N + 1:]
        z, g = evaluate(m, p, t)
        r = z[idx] / m.zt[idx]; d = E.db(g, m.gt)
        er = (z - scale) / (z + scale) - (m.zt - scale) / (m.zt + scale)
        return np.r_[4 * np.log(abs(r)), 5 * np.angle(r), .9 * er[near].real, .9 * er[near].imag,
                     .4 * er[high].real, .4 * er[high].imag, .36 * er[low].real, .36 * er[low].imag,
                     W_LO * er[sub].real, W_LO * er[sub].imag,
                     .3 * np.maximum(d[idx] - QUIET, 0), .05 * np.maximum(d[band] + 17, 0),
                     .16 * np.diff(p[:-1], 2), W_DC * max(dc(p, t) - DC_CAP, 0)]

    fit = least_squares(error, np.clip(x0, lo + 1e-8, hi - 1e-8), bounds=(lo, hi), max_nfev=120,
                        x_scale="jac", ftol=2e-6, xtol=2e-6, verbose=1)
    x = fit.x; p, t = x[:N + 1], x[N + 1:]
    z, g = evaluate(dense, p, t, n=160)
    i = [np.argmin(abs(dense.f - q)) for q in peaks]
    r = z[i] / dense.zt[i]; d = E.db(g, dense.gt); bd = (dense.f >= 170) & (dense.f <= 1600)
    res = dict(status="1D computed only; not printed/measured", main=p.tolist(),
               termination=dict(zip(["bleed_d_mm", "bleed_L_mm", "chamber_cc", "outlet_d_mm", "outlet_L_mm"], t.tolist())),
               dc_Pa=dc(p, t), stress_dc_Pa=dc(p, t, stress=True),
               same_f_ratio=np.abs(r).tolist(), phase_deg=np.angle(r, deg=True).tolist(),
               target_transfer_dB=d[i].tolist(), band_worst_dB=float(d[bd].max()),
               band_worst_f=float(dense.f[bd][np.argmax(d[bd])]),
               main_cc=float(B.vol(p)), chamber_helmholtz_Hz=float(A.C / 2 / np.pi * np.sqrt(np.pi * (t[3] * 5e-4) ** 2 / (t[2] * 1e-6 * (t[4] + .7 * t[3]) * 1e-3))))
    res.update(f_lo=F_LO, w_lo=W_LO, start=START, dc_cap=DC_CAP, chamber_r_mm=CH_R, term_hi=TERM_HI)
    json.dump(res, open(os.path.join(HERE, "results", OUTFILE), "w"), indent=1)
    print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, (list, float)) else v) for k, v in res.items() if k != "main"}, indent=0))
