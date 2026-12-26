"""What do the plugged drains do? (computed)  Design r1 without drains, with closed plugs, with leaking plugs, and left open.
Usage: python3 drain_check.py results/cad_report_tv2_r1d.json -> results/drain_check.json; also writes results/tv2_r1d.json (closed plugs, chambers rebuilt)."""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, "../cad")
import numpy as np, tv2, tv2_ease as E, tv2_tune as T, tv2_ports as TP
rep = json.load(open(sys.argv[1])); base = json.load(open("results/tv2_r1.json"))["tv"]; L = json.load(open("results/layout_tv2_r1d.json")); b, c = rep["drains"]
fn = "results/tv2_r1d.json"
if not os.path.exists(fn):
    q, r = TP.ports({k: v for k, v in base.items() if k not in T.FIX}, L, .8); q["bends"] = base["bends"]; q["c0_cc"], q["c1_cc"] = map(float, r["chambers_cc"])
    q["drain_bore"] = dict(s_mm=b["s"], cc=b["recess_cc"], len_mm=b["plug_mm"]); q["drain_c1"] = dict(cc=c["recess_cc"], len_mm=c["plug_mm"])
    json.dump(dict(model="tv2", status="computed; r1 with two plugged drains, chambers rebuilt", tv=q), open(fn, "w"), indent=1)
q = json.load(open(fn))["tv"]
w = lambda bo={}, c1={}: dict(q, drain_bore=dict(q["drain_bore"], **bo), drain_c1=dict(q["drain_c1"], **c1))
C = {"r1 no drains": base, "closed": q, "bore leak 0.02 mm": w(dict(gap_mm=.02)), "bore leak 0.05 mm": w(dict(gap_mm=.05)), "bore leak 0.10 mm": w(dict(gap_mm=.1)), "bore leak 0.20 mm": w(dict(gap_mm=.2)), "bore unplugged": w(dict(open_mm=3.8)), "c1 leak 0.10 mm": w({}, dict(gap_mm=.1)), "c1 open 1 mm hole": w({}, dict(open_mm=1.)), "c1 unplugged": w({}, dict(open_mm=3.8)), "bore unplugged, no bore resonance check": None}
C.pop("bore unplugged, no bore resonance check"); names = list(C); y = np.array([E.met(p) for p in C.values()]); s, sh, ce = E.lips(list(C.values()), keep=1.); out = {}
for i, n in enumerate(names):
    out[n] = dict(res_cents=(y[i, :6] - y[0, :6]).round(1).tolist(), dh=(y[i, 8:] - y[0, 8:]).round(2).tolist(), loud=round(y[i, 7] / 3, 2), dc=round(1 + y[i, 6] / 100, 4), sound=s[i].round(1).tolist(), short=float(sh[i]), cents=ce[i].round(0).tolist())
    print(f"{n:20s}", out[n], flush=True)
json.dump(out, open("results/drain_check.json", "w"), indent=1)
