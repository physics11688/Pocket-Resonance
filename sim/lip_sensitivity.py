"""Robustness of the lip-simulation verdict to lip parameters (Ql, mu).
Prints, for each resonator, which partials n=2..8 (C4 G4 C5 E5 G5 Bb5 C6) can be
sustained within +-100 cents ('●') for any lip frequency 170-1000 Hz and mouth
pressure 3 or 6 kPa.  Usage: python3 sim/lip_sensitivity.py"""
import os, json
import numpy as np
from multiprocessing import Pool
import lip_sim as L

P = 116.5 * np.arange(2, 9)
FLS = np.geomspace(170, 1000, 60)


def job(a):
    nm, fl, pm, Ql, mu = a
    L.LIP["Ql"] = Ql; L.LIP["mu300"] = mu
    p, _ = L.simulate(nm, fl, pm)
    return nm, Ql, mu, L.analyse(p, pm)[0]


if __name__ == "__main__":
    grid = [(Ql, mu) for Ql in (3.0, 5.0, 8.0) for mu in (0.8, 1.5, 3.0)]
    jobs = [(nm, fl, pm, Ql, mu) for nm in L.NAMES for Ql, mu in grid
            for fl in FLS for pm in (3000.0, 6000.0)]
    with Pool() as pool:
        R = pool.map(job, jobs, chunksize=8)
    table = {}
    for Ql, mu in grid:
        row = {}
        for nm in L.NAMES:
            fs = [r[3] for r in R if r[0] == nm and r[1] == Ql and r[2] == mu and r[3] > 0]
            row[nm] = "".join("●" if any(abs(1200 * np.log2(f / t)) < 100 for f in fs) else "·" for t in P)
        table[f"Ql={Ql} mu={mu}"] = row
        print(f"Ql={Ql} mu={mu}:  " + "   ".join(f"{k}:{v}" for k, v in row.items()))
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json.dump(table, open(os.path.join(root, "sim/results/lip_sensitivity.json"), "w"),
              ensure_ascii=False, indent=1)
