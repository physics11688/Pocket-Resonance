"""
Closed-pipe v0.2: optimise the bore profile so that the impedance peaks at the
lips (n = 2..8 of Bb) are in tune AND at least ~0.85x as strong as the
reference trumpet model -- v0.1 was only 0.55-0.8x in C4-E5, which made the
mid range hard to sustain in sim/lip_sim.py.

Parametrisation (all along the acoustic axis, shank tip -> closed end):
  r_k at NCTRL equally spaced control points (piecewise-linear profile)
  L      total length
  bleed  inertive bleed (d, length) at the closed end, muffler as v0.1
Evaluated with the same 1D lossy transfer-matrix model (sim/acoustics.py).

Usage: python3 sim/opt_v02_bore.py [maxiter]   -> sim/results/v02_bore.json
"""
import os, sys, json
import numpy as np
from scipy.optimize import differential_evolution
import acoustics as A



def _darcy(Re, rough_rel=0.0):
    """Churchill (1977) all-regime Darcy factor; same as sim/review/physics_review.py
    (copied, not imported: importing that audit switches acoustics.RADIATION to legacy)."""
    a = (2.457 * np.log(1 / ((7 / Re) ** .9 + .27 * rough_rel))) ** 16
    b = (37530 / Re) ** 16
    return 8 * ((8 / Re) ** 12 + (a + b) ** (-1.5)) ** (1 / 12)


def pipe_drop(q, d, length, k=0.0):
    """Darcy-Weisbach + local loss K, smooth straight pipe."""
    v = q / (np.pi * d * d / 4)
    Re = A.RHO * v * d / A.ETA
    return (_darcy(Re) * length / d + k) * A.RHO * v * v / 2

DC_FLOW = 2e-4          # m3/s
DC_LIMIT = 1000.0       # Pa, soft limit on added mean-flow loss (MP excluded)
R_FOAM = 2e6            # assumed, unmeasured

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F = np.linspace(170, 1050, 900)
W = 2 * np.pi * F
TGT = 116.5 * np.arange(2, 9)
NCTRL = int(os.environ.get("NCTRL", 6))
# control-point positions (fraction of L).  6 points: equally spaced (C02).
# 8 points (C03 trial): denser near the input, where the high peaks are set.
CTRL_S = {6: np.linspace(0, 1, 6), 8: np.array([0, .04, .1, .2, .4, .6, .8, 1.0])}
R_MAX = float(os.environ.get("R_MAX", 9.0))
SEG = 0.01                                  # 10 mm discretisation

MP = A.mouthpiece(W)
T, ZL, _ = A.trumpet(W)
ZT = A.zin_and_uout(T, ZL)[0]


def peaks(Z):
    m = np.abs(Z)
    i = np.where((m[1:-1] > m[:-2]) & (m[1:-1] > m[2:]))[0] + 1
    return F[i], m[i], i


TF, TM, _ = peaks(ZT)
TREF = np.array([TM[np.argmin(abs(TF - t))] for t in TGT])
# Tune to the reference trumpet's own peak frequencies (not the ideal harmonic
# series): the lips play relative to the peaks, so matching them should give the
# same played pitch as on the trumpet.  Set TUNE_TO = "harmonic" for the old aim.
TUNE_TO = os.environ.get("TUNE_TO", "trumpet")
TPEAK = np.array([TF[np.argmin(abs(TF - t))] for t in TGT])
AIM = TPEAK if TUNE_TO == "trumpet" else TGT
# Optional played-pitch correction (C03 and later): cents by which the lips play
# this kind of bore sharp of its own peak, relative to the trumpet (measured in
# the lip simulation of the previous candidate).  Aim the peaks the other way.
_sh = os.environ.get("AIM_SHIFT_CENTS")
AIM_SHIFT = np.array([float(v) for v in _sh.split(",")]) if _sh else np.zeros(len(TGT))
AIM = AIM * 2 ** (-AIM_SHIFT / 1200)
_rm = os.environ.get("RATIO_MIN")
RATIO_MIN = np.array([float(v) for v in _rm.split(",")]) if _rm else np.full(len(TGT), 0.9)
X0 = os.environ.get("X0")              # json with "x" to seed the population
OUTFILE = os.environ.get("OUT", "v02_bore.json")


def muffler_end(w, bleed_d, bleed_L, U0=2e-4):
    """impedance of bleed + muffler seen from the closed end (as v0.1)."""
    p = dict(bleed_d=bleed_d, bleed_L=bleed_L, U0=U0, ch_d=42e-3, ch_L=0.072,
             out_d=2.5e-3, out_L=2.5e-3, n_out=7, R_out=R_FOAM)
    ab = p["bleed_d"] / 2; Sb = np.pi * ab**2
    ao = p["out_d"] / 2
    T_hole = A.mm(A.cyl(w, ao, p["out_L"] + 0.6 * ao), A.series_R(p["R_out"] * p["n_out"]))
    Zh, _ = A.zin_and_uout(T_hole, A.z_rad(w, ao))
    Zch, _ = A.zin_and_uout(A.cyl(w, p["ch_d"] / 2, p["ch_L"]), Zh / p["n_out"])
    Tb = A.chain([A.cyl(w, ab, p["bleed_L"] + 0.6 * ab), A.series_R(A.RHO * U0 / Sb**2)])
    return A.zin_and_uout(Tb, Zch)[0]


def profile(x):
    n_c = len(x) - 3                      # works for any stored candidate
    r = np.array(x[:n_c]) * 1e-3
    L = x[n_c]
    n = int(round(L / SEG))
    s = (np.arange(n) + 0.5) / n
    rs = np.interp(s, CTRL_S[n_c], r)
    return rs, L / n


def zin(x, w=W, mp=MP):
    rs, dl = profile(x)
    Tm = A.chain([mp, A.cone(w, 4.4e-3, rs[0], 10e-3, n=5)] + [A.cyl(w, a, dl) for a in rs])
    Zend = muffler_end(w, x[-2] * 1e-3, x[-1] * 1e-3)
    return A.zin_and_uout(Tm, Zend)[0]


def evaluate(x):
    Z = zin(x)
    pf, pm, _ = peaks(Z)
    cents, ratio = [], []
    for t, h, aim in zip(TGT, TREF, AIM):
        j = np.argmin(abs(pf - t))
        cents.append(1200 * np.log2(pf[j] / aim)); ratio.append(pm[j] / h)
    # strong peaks that are not near any target (wolf notes)
    spur = [m / 1e6 for f, m in zip(pf, pm)
            if np.min(abs(1200 * np.log2(f / TGT))) > 120 and m > 20e6]
    return np.array(cents), np.array(ratio), spur


def dc_drop(x, q=DC_FLOW):
    """mean-flow loss: bore friction + bleed (K=1) + 7 holes (K=1) + assumed foam."""
    rs, dl = profile(x)
    d = sum(pipe_drop(q, 2 * a, dl) for a in rs)
    d += pipe_drop(q, x[-2] * 1e-3, x[-1] * 1e-3, k=1)
    d += pipe_drop(q / 7, 2.5e-3, 2.5e-3, k=1)
    return d + R_FOAM * q


def cost(x):
    try:
        c, r, spur = evaluate(x)
    except Exception:
        return 1e6
    j = np.sum((c / 10) ** 2)
    j += 400 * np.sum(np.clip(RATIO_MIN - r, 0, None) ** 2)    # want >= 0.9x trumpet (default)
    j += 20 * np.sum(np.clip(r - 2.0, 0, None) ** 2)            # avoid huge peaks
    j += sum(spur)
    j += 0.05 * max(0.0, dc_drop(x) - DC_LIMIT)
    return j


BOUNDS = [(3.5, R_MAX)] * NCTRL + [(1.15, 1.6), (2.5, 5.0), (60, 200)]
V01 = [4.75] * NCTRL + [1.255, 3.0, 100]

if __name__ == "__main__":
    maxiter = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    c0, r0, _ = evaluate(V01)
    print("v0.1 (no end bulb) cents", np.round(c0).astype(int), "ratio", np.round(r0, 2))
    kw = dict(x0=json.load(open(X0))["x"]) if X0 else {}
    res = differential_evolution(cost, BOUNDS, maxiter=maxiter, popsize=12, seed=3, **kw,
                                 tol=1e-7, polish=False, workers=-1, updating="deferred")
    x = res.x
    c, r, spur = evaluate(x)
    rs, dl = profile(x)
    print("best cost", round(res.fun, 2))
    print("radii mm", np.round(x[:NCTRL], 2), "L", round(x[NCTRL], 3),
          "bleed d/L mm", round(x[NCTRL + 1], 2), round(x[NCTRL + 2]))
    print("cents", np.round(c).astype(int))
    print("ratio", np.round(r, 2), "spurious MOhm", np.round(spur, 1))
    vol = np.sum(np.pi * rs**2 * dl) * 1e6
    print(f"air volume of bore {vol:.0f} cc")
    print(f"mean-flow loss at 0.2 L/s: {dc_drop(x):.0f} Pa (incl. assumed foam {R_FOAM*DC_FLOW:.0f} Pa)")
    os.makedirs(os.path.join(ROOT, "sim/results"), exist_ok=True)
    json.dump(dict(x=list(map(float, x)), cents=list(map(float, c)), ratio=list(map(float, r)),
                   bore_air_cc=float(vol), nctrl=NCTRL, ctrl_s=CTRL_S[NCTRL].tolist(), tune_to=TUNE_TO,
                   cents_vs="trumpet peaks" if TUNE_TO == "trumpet" else "harmonic series",
                   dc_drop_Pa_0p2Lps=float(dc_drop(x)), radiation=A.RADIATION,
                   aim_shift_cents=list(map(float, AIM_SHIFT)), ratio_min=list(map(float, RATIO_MIN))),
              open(os.path.join(ROOT, "sim/results", OUTFILE), "w"), indent=1)


def radiated(x, w=W):
    """radiated volume velocity per unit lip-side pressure (bleed -> muffler -> air)."""
    rs, dl = profile(x)
    Tm = A.chain([A.mouthpiece(w), A.cone(w, 4.4e-3, rs[0], 10e-3, n=5)] + [A.cyl(w, a, dl) for a in rs])
    dummy = dict(bore_d=9.5e-3, L=0.1, bleed_d=x[-2] * 1e-3, bleed_L=x[-1] * 1e-3,
                 U0=2e-4, ch_d=42e-3, ch_L=0.072, out_d=2.5e-3, out_L=2.5e-3, n_out=7, R_out=R_FOAM)
    _, Zend, urad_per_pend = A.device_parts(w, dummy)
    Zin, u_end = A.zin_and_uout(Tm, Zend)
    return Zin, urad_per_pend * Zend * u_end
