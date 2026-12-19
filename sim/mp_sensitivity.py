"""Does C02 still behave like the trumpet with other mouthpieces?
For each mouthpiece variant (acoustics.MP_VARIANTS, rough, not measured parts)
the SAME mouthpiece is put on the reference trumpet and on C02, and the lip gate
of lip_sensitivity.py is run (Q_l 5 and 8, mu 0.8/1.5/3.0).
Also prints peak-height ratio and peak-frequency offset of C02 vs the trumpet
with that mouthpiece.  Usage: python3 sim/mp_sensitivity.py
-> sim/results/mp_sensitivity.json"""
import os, json
import numpy as np
from multiprocessing import Pool
import acoustics as A
import lip_sim as L
import opt_v02_bore as O

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = 116.5 * np.arange(2, 9)
FLS = np.geomspace(170, 1000, 50)
NAMES = ["trumpet", "C02"]


def set_mp(name):
    A.MP_SPEC = A.MP_VARIANTS[name]
    L._Z.clear()


def job(a):
    mp, nm, fl, pm, Ql, mu = a
    set_mp(mp)
    L.LIP["Ql"] = Ql; L.LIP["mu300"] = mu
    p, _ = L.simulate(nm, fl, pm)
    return mp, nm, Ql, mu, L.analyse(p, pm)[0]


def passive(mp):
    set_mp(mp)
    f = np.linspace(170, 1050, 1800); w = 2 * np.pi * f
    T, ZL, _ = A.trumpet(w); Zt = A.zin_and_uout(T, ZL)[0]
    x = json.load(open(os.path.join(ROOT, "sim/results/v02_bore.json")))["x"]
    Zc = O.zin(x, w, A.mouthpiece(w))
    out = []
    for Z in (Zt, Zc):
        m = abs(Z); i = np.where((m[1:-1] > m[:-2]) & (m[1:-1] > m[2:]))[0] + 1
        out.append([(f[i[np.argmin(abs(f[i] - t))]], m[i[np.argmin(abs(f[i] - t))]]) for t in P])
    cents = [1200 * np.log2(c[0] / t[0]) for t, c in zip(*out)]
    ratio = [c[1] / t[1] for t, c in zip(*out)]
    return cents, ratio


if __name__ == "__main__":
    mps = list(A.MP_VARIANTS)
    grid = [(Ql, mu) for Ql in (5.0, 8.0) for mu in (0.8, 1.5, 3.0)]
    jobs = [(mp, nm, fl, pm, Ql, mu) for mp in mps for nm in NAMES for Ql, mu in grid
            for fl in FLS for pm in (3000.0, 6000.0)]
    with Pool() as pool:
        R = pool.map(job, jobs, chunksize=8)
    res = {}
    for mp in mps:
        cents, ratio = passive(mp)
        gate = {}
        for nm in NAMES:
            ok = 0; marks = []
            for Ql, mu in grid:
                fs = [r[4] for r in R if r[0] == mp and r[1] == nm and r[2] == Ql and r[3] == mu and r[4] > 0]
                m = "".join("●" if any(abs(1200 * np.log2(f / t)) < 100 for f in fs) else "·" for t in P)
                marks.append(m)
            gate[nm] = marks
        res[mp] = dict(peak_cents_vs_trumpet=cents, peak_ratio_vs_trumpet=ratio, gate=gate)
        print(f"{mp:15s} C02-vs-trumpet peak cents {np.round(cents).astype(int)} ratio {np.round(ratio, 2)}")
        for nm in NAMES:
            print(f"   {nm:8s} " + " ".join(gate[nm]))
    json.dump(dict(grid=[f"Ql={a} mu={b}" for a, b in grid], results=res),
              open(os.path.join(ROOT, "sim/results/mp_sensitivity.json"), "w"), ensure_ascii=False, indent=1)
