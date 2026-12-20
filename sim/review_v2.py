"""Held-out check with the v2 metrics (feel_robust.feel_many2) on the same 11
conditions as review_c12_warp.py: shifts {-2,0,+1,+4,+7} cents and 6 print
copies (seed 7) at +2.5 cents.  Trumpet reference: feel_robust.TRUMPET2.
Run: cd sim && python3 review_v2.py c13_mc.json c14_v2.json -> results/review_v2_<names>.json"""
import json, os, sys
import numpy as np
import feel_robust as FR

files = sys.argv[1:]; names = [os.path.basename(f).replace(".json", "") for f in files]
ds = {}
for n, f in zip(names, files):
    b = FR.load(f)
    for w in (-2.0, 0.0, 1.0, 4.0, 7.0):
        ds[f"{n}|w{w:+.0f}"] = dict(b, _warp_cents=w)
    rng = np.random.default_rng(7)
    for i in range(6):
        ds[f"{n}|mc{i}"] = dict(FR.perturb(b, rng), _warp_cents=2.5)
R = FR.feel_many2(ds, os.cpu_count())
T2 = FR.TRUMPET2; summ = {}
for n in names:
    vs = [v for k, v in R.items() if k.split("|")[0] == n]
    for k, v in R.items():
        if k.split("|")[0] == n:
            print(f"{k:22s} dc {v['dc_max']:.4f} loud {v['loud_max']:6.1f} sound100 {v['sound100']} "
                  f"cents {[None if c is None else round(c) for c in v['cents']]} capN {v['capN2']:.0f}/{v['capN4']:.0f}")
    summ[n] = dict(sound100_min=[min(v["sound100"][i] for v in vs) for i in range(7)],
                   sound100_mean=[round(float(np.mean([v["sound100"][i] for v in vs])), 1) for i in range(7)],
                   short_total=int(sum(max(0, t - v["sound100"][i]) for v in vs for i, t in enumerate(T2["sound100"]))),
                   cents_mean=[round(float(np.mean([v["cents"][i] for v in vs if v["cents"][i] is not None])), 1) for i in range(7)],
                   cents_absmax=[round(float(max([abs(v["cents"][i]) for v in vs if v["cents"][i] is not None] or [np.nan])), 1) for i in range(7)],
                   capN2_mean=float(np.mean([v["capN2"] for v in vs])), capN4_mean=float(np.mean([v["capN4"] for v in vs])),
                   dc_max=float(max(v["dc_max"] for v in vs)), loud_max=float(max(v["loud_max"] for v in vs)), n=len(vs))
    print(n, json.dumps(summ[n]))
json.dump(dict(trumpet=T2, summary=summ, rows=R),
          open(os.path.join(FR.HERE, "results", f"review_v2_{'_'.join(names)}.json"), "w"), indent=1)
