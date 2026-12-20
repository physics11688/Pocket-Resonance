"""Performance of a design packed compactly (layout D of pack_compact.py:
Ø106 x 158 mm, main coil radius 38.7 mm running through the chambers).

The 3D effects are applied to the 1D model as a uniform resonance shift
(Z_w(f) = Z(f / 2^(c/1200)), as in review_c12_warp.py):
  * +2.5 cents: full 3D C11 model at coil radius 64 (c11_fem3d.json)
  * +DELTA cents: coil radius 64 -> 38.7, main bore 3D FEM
    (compact_bend3d.json: +4.5..+5.3 over 216-1035 Hz, mean 4.9)
Chamber shape: compact_chamber3d.json (lowest chamber mode 1845 Hz with the
coil inside vs 1979 Hz empty) -> chambers kept as plain volumes here.
Cases (nominal + NMC print-tolerance copies, seed 7):
  normal      : +2.5
  compact     : +2.5 + DELTA, same dimensions
  compact_fix : +2.5 + DELTA, main bore lengthened by 2^(DELTA/1200)
Run: cd sim && python3 review_compact.py c12_warp.json  -> results/review_compact_<name>.json"""
import json, os, sys
import numpy as np
import feel_robust as FR

DELTA = float(np.mean([y["cents"] - x["cents"] for x, y in zip(
    *(json.load(open(os.path.join(FR.HERE, "results", "compact_bend3d.json")))["runs"][k]["modes"] for k in ("64.0", "38.7")))]))
NMC = int(os.environ.get("NMC", 6))
fn = sys.argv[1]; b = FR.load(fn); name = os.path.basename(fn).replace(".json", "")
fix = dict(b, main=list(b["main"][:-1]) + [b["main"][-1] * 2 ** (DELTA / 1200)])
cases = dict(normal=(b, 2.5), compact=(b, 2.5 + DELTA), compact_fix=(fix, 2.5 + DELTA))
ds = {}
for c, (d, w) in cases.items():
    ds[f"{c}_nom"] = dict(d, _warp_cents=w)
    rng = np.random.default_rng(7)
    for i in range(NMC):
        ds[f"{c}_mc{i}"] = dict(FR.perturb(d, rng), _warp_cents=w)
R = FR.feel_many(ds, os.cpu_count())
T = FR.TRUMPET["onset"]; summ = {}
for c in cases:
    vs = [v for k, v in R.items() if k.rsplit("_", 1)[0] == c]
    for k, v in R.items():
        if k.rsplit("_", 1)[0] == c:
            print(f"{k:16s} dc {v['dc_max']:.4f} loud {v['loud_max']:6.1f} onset {v['onset']} cap {v['cap2']:5.0f}/{v['cap4']:5.0f}")
    summ[c] = dict(nominal=R[f"{c}_nom"], onset_min=[int(min(v["onset"][i] for v in vs)) for i in range(7)],
                   short_total=int(sum(sum(max(0, t - o) for t, o in zip(T, v["onset"])) for v in vs)),
                   cap2_mean=float(np.mean([v["cap2"] for v in vs])), cap4_mean=float(np.mean([v["cap4"] for v in vs])),
                   dc_max=float(max(v["dc_max"] for v in vs)), loud_max=float(max(v["loud_max"] for v in vs)), n=len(vs))
    print(c, json.dumps({k: v for k, v in summ[c].items() if k != "nominal"}))
json.dump(dict(design=name, delta_cents=DELTA, main_fix_mm=(fix["main"][-1] - b["main"][-1]) * 1000, nmc=NMC,
               trumpet=FR.TRUMPET, summary=summ, rows=R),
          open(os.path.join(FR.HERE, "results", f"review_compact_{name}.json"), "w"), indent=1)
