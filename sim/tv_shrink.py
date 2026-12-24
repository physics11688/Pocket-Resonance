"""Plan T size homotopy (computed, 1D): keep a known-good device's input impedance (REF, e.g. tv_q5_es,
which plays well in the lip model) while the bottle-size volume is pushed down step by step.
Each step lowers VOL_T and re-fits all parameters with a bounded compass (pattern) search
on tv_opt.J (J has kinks from peak picking, so gradient methods stop at once) (REF makes J compare with the REF device instead of the trumpet).
Env as tv_opt (REF, VOLMODE=bottle, W_V, DC_HI, LOUD_T, A_MAX, ...); STEPS="600,580,560,545".
Usage: python3 tv_shrink.py <start.json> <out_prefix>   -> results/<out_prefix>_<vol>.json per step"""
import os, sys, json
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tv, tv_opt as T

start, pre = sys.argv[1], sys.argv[2]
p0 = dict(tv.DEFAULT); p0.update(json.load(open(os.path.join(HERE, "results", start)))["tv"])
keys = [k for k in T.B if k in p0]
lo = np.array([T.B[k][0] for k in keys]); hi = np.array([T.B[k][1] for k in keys])
for st in [float(s) for s in os.environ.get("STEPS", "600,580,560,545").split(",")]:
    T.VOL_T = st
    x0 = np.clip((np.array([p0[k] for k in keys]) - lo) / (hi - lo), 0, 1)
    to_p = lambda x: {**p0, **dict(zip(keys, lo + (hi - lo) * np.clip(x, 0, 1)))}
    f = lambda x: T.J(to_p(x), True)[0]
    x, fx, d = x0.copy(), f(x0), float(os.environ.get("D0", 0.03))
    for it in range(int(os.environ.get("ITERS", 40))):
        moved = False
        for i in np.random.default_rng(it).permutation(len(keys)):
            for sgn in (-1, 1):
                y = x.copy(); y[i] = np.clip(y[i] + sgn * d, 0, 1)
                fy = f(y)
                if fy < fx - 1e-6: x, fx, moved = y, fy, True; break
        if not moved:
            d /= 2
            if d < 2e-4: break
    class r: pass
    r.x = x
    p0 = to_p(r.x); j, m = T.J(p0, True)
    T.show(f"step {st:.0f}: J {j:.3f}", p0, m)
    json.dump(dict(model="tv", tv=p0, status=f"computed: tv_shrink homotopy from {start}, REF={os.environ.get('REF')}, VOL_T={st:.0f} ({T.VOLMODE})"),
              open(os.path.join(HERE, "results", f"{pre}_{st:.0f}.json"), "w"), indent=1)
    sys.stdout.flush()
