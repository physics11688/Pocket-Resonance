"""Held-out check of C12 (warp-robust) vs C11.

C12 was trained on resonance shifts {-3.5,-0.5,2.5,5.5,8.5} cents (no MC).
Here: unseen shifts {-2,0,1,4,7} and print-tolerance MC copies (seed 7,
not used in training) with the 3D shift +2.5 cents applied on top.
Run: cd sim && python3 review_c12_warp.py
"""
import json, os, sys
import numpy as np
import feel_robust as FR

WARPS = [-2.0, 0.0, 1.0, 4.0, 7.0]
NMC = int(os.environ.get("NMC", 6))
names = {"C11": "c11_feel_b.json", "C12": "c12_warp.json"}
ds = {}
for n, f in names.items():
    b = FR.load(f)
    for w in WARPS:
        ds[f"{n}_w{w:+.0f}"] = dict(b, _warp_cents=w)
    rng = np.random.default_rng(7)
    for i in range(NMC):
        ds[f"{n}_mc{i}"] = dict(FR.perturb(b, rng), _warp_cents=2.5)
R = FR.feel_many(ds, os.cpu_count())
T = FR.TRUMPET["onset"]
summ = {}
for n in names:
    rows = {k: v for k, v in R.items() if k.startswith(n + "_")}
    for k, v in rows.items():
        short = sum(max(0, t - o) for t, o in zip(T, v["onset"]))
        print(f"{k:10s} dc {v['dc_max']:.4f} loud {v['loud_max']:6.1f} onset {v['onset']} short {short} "
              f"cap {v['cap2']:5.0f}/{v['cap4']:5.0f}")
    vs = list(rows.values())
    summ[n] = dict(
        cap2_mean=float(np.mean([v["cap2"] for v in vs])), cap4_mean=float(np.mean([v["cap4"] for v in vs])),
        cap_worst=float(max(v["cap2"] + v["cap4"] for v in vs)),
        onset_min=[int(min(v["onset"][i] for v in vs)) for i in range(7)],
        onset_mean=[float(np.mean([v["onset"][i] for v in vs])) for i in range(7)],
        short_total=int(sum(sum(max(0, t - o) for t, o in zip(T, v["onset"])) for v in vs)),
        copies_with_short=int(sum(any(o < t for t, o in zip(T, v["onset"])) for v in vs)),
        dc_max=float(max(v["dc_max"] for v in vs)), loud_max=float(max(v["loud_max"] for v in vs)),
        n=len(vs))
    print(n, json.dumps(summ[n]))
json.dump(dict(trumpet=FR.TRUMPET, warps=WARPS, nmc=NMC, summary=summ,
               rows={k: v for k, v in R.items()}),
          open(os.path.join(FR.HERE, "results", "review_c12_warp.json"), "w"), indent=1)
