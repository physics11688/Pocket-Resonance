"""「ツボに入る感じ」(slotting) in the one-mass lip model -- computed, not measured.

The lips are swept in their own natural frequency f_l (fine grid, 170-1000 Hz)
at fixed mouth pressure.  Where the instrument "holds" a partial, the played
pitch stays near the resonance while f_l moves: a flat plateau.
Per partial n (played within +-100 cents of n*116.5 Hz):
  width  = range of f_l (cents) over which partial n is the sounding regime
  slope  = d(played cents)/d(f_l cents) over that range (0 = perfectly held,
           1 = pitch just follows the lips = no slot)
  spread = played-pitch span (cents) over that range
Instruments: trumpet model, C02, C02-NF (8x160 outlet), E2B-0.4 (ChatGPT),
C04 (results/c04_feel.json).  Lip Q_l=5, mu=1.5, pm 3 and 6 kPa.
Note: lip_sim truncates the impulse response (ChatGPT review): the DC part is
not reliable, so this is an AC "slot" comparison only.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/slot_metric.py -> results/slot_metric.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "review"))
import lip_sim as L
import acoustics as A

P = 116.5 * np.arange(2, 9)
FLS = np.geomspace(170, 1000, 260)
PMS = (3000.0, 6000.0)


def impedances():
    f = np.fft.rfftfreq(L.NFFT, 1 / L.FS); f[0] = 0.5; w = 2 * np.pi * f
    Z = {}
    T, ZL, _ = A.trumpet(w); Z["trumpet"] = A.zin_and_uout(T, ZL)[0]
    import opt_v02_bore as O
    x = json.load(open(os.path.join(HERE, "results/v02_bore.json")))["x"]
    Z["C02"] = O.zin(x, w, A.mouthpiece(w))
    import muffler_nofoam as M
    Tb = M.chain_bore(w)
    Z["C02-NF"] = M.evaluate(dict(M.BASE, out_d=8e-3, out_L=0.16), Tb, w)[0]
    cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
    import e05_broadband as B
    import opt_c04_feel as C
    os.chdir(cwd)
    m = B.E.Model(f, n=140)
    raw = json.load(open(os.path.join(HERE, "review/e05_broadband_results.json")))
    Z["E2B-0.4"] = m.eval(raw["termination"], "E2", main=B.matrix(m, raw["results"][0]["main"]), side_radius_mm=16.)[0]
    c4 = json.load(open(os.path.join(HERE, "results/c04_feel.json")))
    Z["C04"] = C.evaluate(m, np.array(c4["main"]), np.array(list(c4["termination"].values())), n=160)[0]
    return Z


def job(a):
    nm, fl, pm = a
    p, _ = L.simulate(nm, fl, pm)
    return nm, fl, pm, L.analyse(p, pm)[0]


if __name__ == "__main__":
    Zs = impedances()
    for k, Z in Zs.items():
        L._Z[k] = np.fft.irfft(Z, L.NFFT)[: L.NFFT // 2]
    names = list(Zs)
    with Pool() as pool:
        R = pool.map(job, [(n, f, pm) for n in names for f in FLS for pm in PMS], chunksize=16)
    out = {}
    print("partial:            " + "   ".join(f"{int(t):>4d}Hz" for t in P))
    for nm in names:
        out[nm] = {}
        for pm in PMS:
            rows = []
            for t in P:
                pts = [(1200 * np.log2(fl / t), 1200 * np.log2(f0 / t)) for n, fl, q, f0 in R
                       if n == nm and q == pm and f0 > 0 and abs(1200 * np.log2(f0 / t)) < 100]
                if len(pts) < 3:
                    rows.append(dict(width=0.0, slope=None, spread=None)); continue
                a = np.array(pts)
                slope = float(np.polyfit(a[:, 0], a[:, 1], 1)[0])
                rows.append(dict(width=float(a[:, 0].max() - a[:, 0].min()), slope=slope,
                                 spread=float(a[:, 1].max() - a[:, 1].min()), median_cents=float(np.median(a[:, 1]))))
            out[nm][str(pm)] = rows
            cell = lambda r: "   ---  " if r["slope"] is None else f"{r['width']:4.0f}/{r['slope']:.2f}"
            print(f"{nm:8s} {pm/1000:.0f}kPa  " + " ".join(cell(r) for r in rows))
    json.dump(dict(note="width = f_l range (cents) holding the partial; slope 0 = held, 1 = follows lips",
                   results=out), open(os.path.join(HERE, "results/slot_metric.json"), "w"), indent=1)
