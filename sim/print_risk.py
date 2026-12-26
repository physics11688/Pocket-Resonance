"""What ordinary print faults do to a finished design (computed, 1D + lip model): holes printed too narrow, extra wall loss from
layer ridges, mouthpiece that does not go in all the way.  Mean starts over 3 pitch shifts; short = shortfall re trumpet per shift, no Bb5.
Usage: python3 print_risk.py tv2_s1 [tv2_m0 ...]  -> results/print_risk_<last>.json"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np, tv2, tv2_ease as E, tv2_screen as SC, feel_robust as FR
from multiprocessing import Pool
A = tv2.A; IX = SC.IX; CC = (-1., 2.5, 6.); ETA = A.ETA


def narrow(p, d):
    q = dict(p)
    for k in q:
        if k[0] == "a" and k[1:].isdigit(): q[k] = q[k] - d / 2
        elif k in ("t1_d", "t2_d", "b0d"): q[k] = q[k] - d
    return q


CASE = {"as drawn": (0., 1., 0.), "holes -0.1 mm": (.1, 1., 0.), "holes -0.2 mm": (.2, 1., 0.), "holes -0.3 mm": (.3, 1., 0.), "wall loss +10 %": (0., 1.1, 0.), "wall loss +20 %": (0., 1.2, 0.), "wall loss +40 %": (0., 1.4, 0.), "mouthpiece 4 mm out": (0., 1., 4.), "-0.2 mm and +20 %": (.2, 1.2, 0.)}
if __name__ == "__main__":
    out = {}; jobs = []
    for n in sys.argv[1:]:
        p = json.load(open(n if os.path.exists(n) else f"results/{n}.json"))["tv"]
        for c, (d, loss, gap) in CASE.items():
            q = narrow(p, d); q["L_mm"] = q["L_mm"] + gap; t = f"{n}|{c}"; out[t] = dict(dc=round(max(tv2.dc_ratio(q) if np.isscalar(tv2.dc_ratio(q)) else tv2.dc_ratio(q)), 3) if not np.isscalar(tv2.dc_ratio(q)) else round(float(tv2.dc_ratio(q)), 3))
            A.ETA = ETA * loss ** 2
            for j, x in enumerate(CC): SC.prep(dict(model="tv2", tv=q), f"{t}|{j}", x)
            y = E.met(q); A.ETA = ETA; out[t].update(peaks_c=y[:6].round(1).tolist(), dh=y[8:].round(2).tolist(), loud=round(y[7] / 3, 1)); jobs += [(f"{t}|{j}", k) for j in range(3) for k in IX]
    T2 = FR.TRUMPET2; cs = {}
    with Pool(4) as P:
        for tag, k, c in P.imap_unordered(FR._onset2, jobs, chunksize=2): cs[tag, k] = c
    for t, o in out.items():
        o["sound"] = [round(float(np.mean([len(cs[f"{t}|{j}", k]) for j in range(3)])), 1) for k in IX]; o["cents"] = [round(float(np.median(sum((list(cs[f"{t}|{j}", k]) for j in range(3)), [])) - T2["med"][k]), 0) if o["sound"][i] else None for i, k in enumerate(IX)]
        o["short"] = round(float(sum(max(0, T2["sound100"][k] - len(cs[f"{t}|{j}", k])) for j in range(3) for k in IX) / 3), 1); print(t, o, flush=True)
    json.dump(out, open(f"results/print_risk_{os.path.basename(sys.argv[-1]).replace(".json", "")}.json", "w"), indent=1)
