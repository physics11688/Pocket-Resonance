"""Does the 3D-vs-1D shift matter for playing?  C11's 1D impedance is warped
by the 3D shift of the playing resonances (+2.8 cent, results/c11_fem3d.json):
Z3(f) = Z1(f / (1+d)); onsets and capped slur compared (computed, 1D lip)."""
import sys, os, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feel_robust as FR, lip_sim as L, counterfactual_band as CF
if __name__ == "__main__":
    r = json.load(open(os.path.join(HERE, "results", "c11_fem3d.json")))
    cents = np.mean([m["cents_3d_minus_1d"] for m in r["playing_modes"]]); d = 2 ** (cents / 1200) - 1
    fn = os.path.join(HERE, "results", "c11_feel_b.json")
    for k, scale in (("c11_1d", 1.0), ("c11_3dshift", 1 + d)):
        L._Z[k] = np.fft.irfft(FR.EV.z_of(fn, FR._F / scale), L.NFFT)[: L.NFFT // 2]
    ks = ("c11_1d", "c11_3dshift")
    with Pool(4) as p:
        R1 = p.map(FR._onset, [(k, n) for k in ks for n in range(7)])
        R2 = p.map(CF.job, [(k, pm, up) for k in ks for pm in (2000., 4000.) for up in (True, False)])
    print(f"shift {cents:+.2f} cent")
    for k in ks:
        print(k, "onset", [c for kk, n, c in sorted(R1) if kk == k], "capped", [int(FR.capped(R2, k, pm)) for pm in (2000., 4000.)])
