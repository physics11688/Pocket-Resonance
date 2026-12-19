"""C02 vs the (unmeasured) foam resistance in the muffler outlet.
R_FOAM in {0, 0.5, 1, 2 (design value), 4, 8} MPa s/m3: passive peak offsets/
ratios, lip-simulation played pitch and onset pressure (Q_l=5, mu=1.5, same
method as opt_v03_lip.py), mean-flow loss and radiated level at the muffler
outlet relative to the design value.  Computed, not measured.
Usage: python3 sim/foam_sensitivity.py  -> sim/results/foam_sensitivity.json"""
import os, json
import numpy as np
from multiprocessing import Pool
import lip_sim as L
import opt_v02_bore as O
import opt_v03_lip as Q

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = json.load(open(os.path.join(ROOT, "sim/results/v02_bore.json")))["x"]
RS = [0.0, 0.5e6, 1e6, 2e6, 4e6, 8e6]


def radiated_db(x):
    """|radiated volume velocity| per unit MP pressure at the 7 targets (dB)."""
    Zin, urad = O.radiated(x)
    g = abs(urad)
    return np.array([20 * np.log10(g[np.argmin(abs(O.F - t))]) for t in O.TGT])


if __name__ == "__main__":
    out = {}
    for R in RS:
        O.R_FOAM = R
        Q._cache.clear(); L._Z.pop("cand", None)
        with Pool() as pool:
            if R == RS[0]:
                ref = Q.played(pool, None); tref = Q.thresholds(pool, None)
            pc = Q.played(pool, X); th = Q.thresholds(pool, X)
        c, r, spur = O.evaluate(X)
        out[R] = dict(peak_cents=c.tolist(), ratio=r.tolist(), played_diff=(pc - ref).tolist(),
                      onset_kPa=(th / 1000).tolist(), dc_Pa=float(O.dc_drop(X)), rad_db=radiated_db(X).tolist())
        print(f"R={R/1e6:3.1f}M peak {np.round(c).astype(int)} ratio {np.round(r,2)} played {np.round(pc-ref).astype(int)}"
              f" onset {np.round(th/1000,1)} dc {O.dc_drop(X):.0f} Pa", flush=True)
    d0 = np.array(out[2e6]["rad_db"])
    for R in RS:
        out[R]["rad_db_vs_design"] = (np.array(out[R]["rad_db"]) - d0).tolist()
        print(f"R={R/1e6:3.1f}M radiated vs design dB {np.round(out[R]['rad_db_vs_design'],1)}")
    json.dump(dict(trumpet_onset_kPa=(tref / 1000).tolist(), results={str(k): v for k, v in out.items()}),
              open(os.path.join(ROOT, "sim/results/foam_sensitivity.json"), "w"), indent=1)
