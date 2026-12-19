"""C03: local optimisation of the C02 bore WITH the lip simulation in the loop.

Passive peak alignment did not predict the played pitch (sum-function proxies
miss the lip-simulation offsets by ~13 cents rms, see worklog 2026-12-20), so
the cost uses the played pitch itself: one-mass lip model (lip_sim.py, Q_l=5,
mu=1.5), lip-frequency sweep 170-1000 Hz (60 points) x mouth pressure 3/6 kPa,
median played pitch per partial, compared with the trumpet model played the
same way.  Plus the passive constraints of opt_v02_bore.py (peak height
>= 0.9x trumpet, >= 1.0x for G4 which had a high threshold, no wolf peaks,
mean-flow loss soft limit) and the onset pressure per partial (<= 1.3x the
trumpet's, bisection as lip_sim.py; WITH_THR=0 to skip).  Nelder-Mead from
START (default C02).  Computed, not measured.

Usage: START=v03_bore.json OUT=v03_lip.json python3 sim/opt_v03_lip.py [maxfev]
"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
import acoustics as A
import lip_sim as L
import opt_v02_bore as O

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = 116.5 * np.arange(2, 9)
FLS = np.geomspace(170, 1000, 60)
PMS = (3000.0, 6000.0)
WITH_THR = os.environ.get("WITH_THR", "1") == "1"
RMIN = np.array([0.9, 1.0, 0.9, 0.9, 0.9, 0.9, 0.9])
_cache = {}


def _imp(x):
    key = tuple(np.round(x, 6))
    if key not in _cache:
        _cache.clear()
        f = np.fft.rfftfreq(L.NFFT, 1 / L.FS); f[0] = 0.5
        Z = O.zin(list(x), 2 * np.pi * f, A.mouthpiece(2 * np.pi * f))
        z = np.fft.irfft(Z, L.NFFT)
        L._Z["cand"] = z[: L.NFFT // 2]
        _cache[key] = True
    return "cand"


def _job(a):
    x, fl, pm = a
    name = "trumpet" if x is None else _imp(x)
    p, _ = L.simulate(name, fl, pm)
    return L.analyse(p, pm)[0]


def _thr(a):
    x, fl = a
    name = "trumpet" if x is None else _imp(x)
    r = L._thresh_job((name, fl))
    return r[2], r[3]


TFL = (0.67, 0.72, 0.77)


def thresholds(pool, x):
    """lowest onset pressure per partial (bisection as lip_sim.py, 3 lip tunings)."""
    res = pool.map(_thr, [(x, t * k) for t in P for k in TFL], chunksize=3)
    out = []
    for t in P:
        th = [p for p, f in res if p == p and abs(1200 * np.log2(f / t)) < 100]
        out.append(min(th) if th else 15000.0)
    return np.array(out)


def played(pool, x):
    fs = np.array(pool.map(_job, [(x, f, pm) for f in FLS for pm in PMS], chunksize=len(FLS) * len(PMS) // 8))
    fs = fs[fs > 0]
    out = []
    for t in P:
        c = 1200 * np.log2(fs / t)
        c = c[abs(c) < 100]
        out.append(np.median(c) if len(c) else np.nan)
    return np.array(out)


def main(maxfev):
    start = os.environ.get("START", "v02_bore.json")
    x0 = np.array(json.load(open(os.path.join(ROOT, "sim/results", start)))["x"])
    lo = np.array([b[0] for b in O.BOUNDS]); hi = np.array([b[1] for b in O.BOUNDS])
    lo = np.r_[[3.5] * (len(x0) - 3), lo[-3:]]; hi = np.r_[[11.0] * (len(x0) - 3), hi[-3:]]
    scale = np.array([0.5] * (len(x0) - 3) + [0.02, 0.3, 10.0])
    hist = []
    with Pool() as pool:
        ref = played(pool, None)
        print("trumpet played cents", np.round(ref).astype(int), flush=True)
        tref = thresholds(pool, None)
        print("trumpet thresholds kPa", np.round(tref / 1000, 2), flush=True)

        def cost(u):
            x = np.clip(x0 + u * scale, lo, hi)
            c, r, spur = O.evaluate(x)
            pc = played(pool, x)
            d = pc - ref
            j = np.sum(np.where(np.isnan(d), 100.0, (np.nan_to_num(d) / 10) ** 2))
            j += 400 * np.sum(np.clip(RMIN - r, 0, None) ** 2) + sum(spur)
            j += 0.05 * max(0.0, O.dc_drop(x) - O.DC_LIMIT)
            th = thresholds(pool, x) if WITH_THR else tref
            j += 20 * np.sum(np.clip(th / tref - 1.3, 0, None) ** 2)   # onset <= 1.3x trumpet
            hist.append((float(j), x.tolist(), d.tolist(), r.tolist(), (th / 1000).tolist()))
            if len(hist) % 10 == 1:
                b = min(hist)
                print(len(hist), "best", round(b[0], 2), "diff", np.round(b[2]).astype(int),
                      "thr kPa", np.round(b[4], 1), flush=True)
            return j

        n = len(x0)
        simplex = np.vstack([np.zeros(n), np.eye(n)])    # one "scale" step per parameter
        minimize(cost, np.zeros(n), method="Nelder-Mead",
                 options=dict(maxfev=maxfev, initial_simplex=simplex, xatol=1e-2, fatol=1e-2, adaptive=True))
    best = min(hist)
    x = np.array(best[1])
    c, r, _ = O.evaluate(x)
    out = dict(x=x.tolist(), cost=best[0], played_diff_vs_trumpet_cents=best[2], ratio=best[3],
               onset_kPa=best[4], trumpet_onset_kPa=(tref / 1000).tolist(),
               peak_cents_vs_trumpet_peaks=c.tolist(), dc_drop_Pa_0p2Lps=float(O.dc_drop(x)),
               trumpet_played_cents=ref.tolist(), lip=dict(L.LIP), nfev=len(hist),
               bore_air_cc=float(np.sum(np.pi * O.profile(x)[0] ** 2 * O.profile(x)[1]) * 1e6),
               radiation=A.RADIATION, start=start, ctrl_s=O.CTRL_S[len(x) - 3].tolist())
    json.dump(out, open(os.path.join(ROOT, "sim/results", os.environ.get("OUT", "v03_lip.json")), "w"), indent=1)
    print(json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else v) for k, v in out.items()}, indent=0))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 250)
