"""C02-NF (foam-free long outlet, sim/muffler_nofoam.py) on ChatGPT's E-series
metrics (sim/review/e01/e05, read-only): same-f complex Z vs trumpet, outlet
volume velocity per equal INPUT volume velocity vs trumpet (dB), DC loss.
1D computed values only.  Usage: OPENBLAS_NUM_THREADS=1 python3 sim/compare_nf_e2b.py"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "review"))
os.chdir(os.path.join(HERE, "review"))
import e05_broadband as B
import muffler_nofoam as M
from scipy.signal import find_peaks
E = B.E
f = np.arange(100., 3400.01, .5); m = E.Model(f, n=140)
p = find_peaks(abs(m.zt))[0]; i = [p[np.argmin(abs(f[p] - t))] for t in E.TARGET]
band = (f >= 170) & (f <= 1600)
db = lambda a, b: 20 * np.log10(abs(a) / abs(b))
out = {}
def row(name, Z, g, dc):
    r = Z[i] / m.zt[i]; d = db(g, m.gt)
    out[name] = dict(dc_Pa=float(dc), same_f_ratio=[float(abs(r).min()), float(abs(r).max())],
                     max_phase_deg=float(abs(np.angle(r, deg=True)).max()),
                     band_worst_dB=float(d[band].max()), target_dB=np.round(d[i], 1).tolist())
row("C02(foam)", m.zb, m.gb, M.O.dc_drop(M.X))
Tb = M.chain_bore(2 * np.pi * f)
for od, oL in ((8e-3, .16), (7e-3, .16), (6e-3, .13)):
    mm_ = dict(M.BASE, out_d=od, out_L=oL); Z, uo = M.evaluate(mm_, Tb, 2 * np.pi * f)
    row(f"C02-NF {od*1e3:.0f}x{oL*1e3:.0f}", Z, uo * Z, M.dc(mm_))
raw = json.loads(open("e05_broadband_results.json").read())
for a in raw["results"]:
    z, g = m.eval(raw["termination"], "E2", main=B.matrix(m, a["main"]), side_radius_mm=16.)
    row(f"E2B-{a['weight']}", z, g, a["dc_Pa"])
for k, v in out.items():
    print(f"{k:16s} DC {v['dc_Pa']:4.0f} Pa  |Z| {v['same_f_ratio'][0]:.2f}-{v['same_f_ratio'][1]:.2f}  phase {v['max_phase_deg']:5.1f}  "
          f"worst {v['band_worst_dB']:6.1f} dB  targets {v['target_dB']}")
json.dump(out, open(os.path.join(HERE, "results/compare_nf_e2b.json"), "w"), indent=1)
