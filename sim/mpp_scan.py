"""Bell-substitute test (hypothesis from root_cause_band/q): add a micro-perforated
shunt (opt_c08_lowres.mpp_shunt) to C22 and see what it does to the peak Q,
resistance, loudness and the 7 notes (v2 metrics, +2.5 cent).  Computed, 1D.
Run: cd sim && python3 mpp_scan.py [c22.json] -> results/mpp_scan.json"""
import os, sys, json, copy
import numpy as np
from multiprocessing import Pool
import feel_robust as FR, root_cause_q as RQ
import lip_sim as L

def with_mpp(d, hd, n, v):
    d = copy.deepcopy(d); d["termination"].update(mpp_hole_d_mm=hd, mpp_N_n=n, mpp_cav_cc=v); return d

if __name__ == "__main__":
    base = FR.load(sys.argv[1] if len(sys.argv) > 1 else "c22.json")
    f = RQ.f; out = []
    grid = [(0.5, n, v) for n in (40, 100, 250) for v in (5, 15, 40)] + [(0.8, n, v) for n in (40, 100) for v in (15, 40)]
    for hd, n, v in [None] + grid if False else [(None, None, None)] + grid:
        d = base if hd is None else with_mpp(base, hd, n, v)
        tag = "mp%s_%s_%s" % (hd, n, v)
        z = FR.EV.z_of(FR._file(d, tag), f / 2 ** (2.5 / 1200)); q = RQ.qs(z)
        dc, ld = FR.static(d, tag)
        row = dict(hd=hd, n=n, v=v, dc=dc, loud=ld, Q=[round(x["Q"], 1) for x in q], f=[round(x["f"]) for x in q])
        print(row, flush=True); out.append(row)
    json.dump(out, open(os.path.join(FR.HERE, "results", "mpp_scan.json"), "w"), indent=1)
