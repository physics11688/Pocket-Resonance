"""Played pitch and threshold of a bore candidate vs the trumpet model, at the
reference lip (Q_l=5, mu=1.5) -- same analysis as plot_lip_sim.py.
Usage: python3 sim/eval_candidate.py v03_bore.json   (prints a table, writes
sim/results/eval_<name>.json).  Computed, not measured."""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import lip_sim as L

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = 116.5 * np.arange(2, 9)
LBL = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]


def table(names, reg, thr):
    out = {}
    for nm in names:
        r = [x for x in reg if x[0] == nm and x[3] > 0]
        rows = []
        for t in P:
            hit = [x[3] for x in r if abs(1200 * np.log2(x[3] / t)) < 100]
            th = [x[2] for x in thr if x[0] == nm and x[2] == x[2] and abs(1200 * np.log2(x[3] / t)) < 100]
            rows.append(dict(n=len(hit), cents=float(np.median(1200 * np.log2(np.array(hit) / t))) if hit else None,
                             thr_Pa=float(min(th)) if th else None))
        out[nm] = rows
    return out


if __name__ == "__main__":
    cand = "bore:" + sys.argv[1]
    names = ["trumpet", cand]
    fls = np.geomspace(170, 1000, 110)
    with Pool() as pool:
        reg = pool.map(L._regime_job, [(n, f, pm) for n in names for f in fls for pm in (3000.0, 6000.0)], chunksize=4)
        thr = pool.map(L._thresh_job, [(n, t * r) for n in names for t in P for r in (0.62, 0.67, 0.72, 0.77, 0.82)], chunksize=2)
    reg = [(r[0], r[1], r[2], r[3]) for r in reg]
    res = table(names, reg, thr)
    print(f"{'':4s} {'trumpet cents/thr':>20s} {sys.argv[1]+' cents/thr':>24s}  diff")
    for k, l in enumerate(LBL):
        a, b = res["trumpet"][k], res[cand][k]
        f = lambda e: "   —" if e["n"] == 0 else f"{e['cents']:+5.0f}c {e['thr_Pa']/1000 if e['thr_Pa'] else float('nan'):4.1f}kPa"
        d = (b["cents"] - a["cents"]) if (a["n"] and b["n"]) else float("nan")
        print(f"{l:4s} {f(a):>20s} {f(b):>24s}  {d:+4.0f}")
    json.dump(res, open(os.path.join(ROOT, "sim/results", "eval_" + sys.argv[1]), "w"), indent=1)
