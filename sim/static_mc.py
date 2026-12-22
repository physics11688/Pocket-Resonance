"""Static print-tolerance Monte Carlo: resistance ratio and loudness (computed, not measured).
usage: [BB_CORR=...] python3 static_mc.py <design.json in results/ or path> [n] [seed]"""
import sys, os, json, numpy as np
import feel_robust as FR
src = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 64; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 777
path = src if os.path.exists(src) else os.path.join("results", src)
d0 = json.load(open(path)); rng = np.random.default_rng(seed)
dcs, ls = [], []
for i in range(n):
    dc, ld = FR.static(FR.perturb(d0, rng), "smc"); dcs.append(dc); ls.append(ld)
out = dict(design=os.path.basename(src), seed=seed, n=n, bb_corr=os.environ.get("BB_CORR"),
           dc_max=max(dcs), loud_worst=max(ls), loud_median=float(np.median(ls)),
           loud_over_m35=int(sum(l > -35 for l in ls)), dc_over=int(sum(d > 1.05 for d in dcs)))
print(out)
json.dump(out, open(os.path.join("results", os.path.basename(src).replace(".json", "_static_mc.json")), "w"), indent=1)
