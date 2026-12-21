"""Tolerance-aware search on the termination of a c08 design, scored directly on
the nonlinear lip model (computed: 1D + one-mass lip; not measured).

Score (lower is better), averaged over the nominal design + N_MC printed copies
(feel_robust.perturb, common random numbers for every candidate):
  (cap2 + cap4)/1000          capped slur settle at 2 and 4 kPa (feel_robust.capped)
  + W_ON * sum_n max(0, onset_trumpet[n] - onset[n])   per copy (W_ON 5 = hard floor)
  + 200 * max(0, dc_nominal - DC_NOM)   static resistance margin (default 1.035)
  + W_LOUD * max(0, loud_nominal - LOUD)     loud_proxy max dB(A) re trumpet (default -35)
Search: (1+LAM) evolution strategy with the 1/5 step rule on the 10 termination
parameters.  Main bore fixed.
Usage: OPENBLAS_NUM_THREADS=1 GEN=30 python3 sim/opt_feel_robust.py <start.json|abs> <out.json>
"""
import os, sys, json, copy, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feel_robust as FR

N_MC = int(os.environ.get("N_MC", 2)); LAM = int(os.environ.get("LAM", 4))
GEN = int(os.environ.get("GEN", 30)); DC_NOM = float(os.environ.get("DC_NOM", 1.035))
LOUD = float(os.environ.get("LOUD", -35.0))
W_ON = float(os.environ.get("W_ON", 0.5)); W_LOUD = float(os.environ.get("W_LOUD", 2.0))
STEP = dict(d=0.4, L=4.0, cc=0.04)
MPP_NMAX = float(os.environ.get("MPP_NMAX", 300)); MPP_DMIN = float(os.environ.get("MPP_DMIN", 0.5))
TR = FR.TRUMPET["onset"]


# WARPS: also score the design with all resonances shifted by these cents
# (3D shift ~+2.5, printing error +-6); the first entry is the nominal copy.
WARPS = [float(x) for x in os.environ.get("WARPS", "0").split(",")]
W_LEN = float(os.environ.get("W_LEN", 0.0))      # step (relative) on the main bore length; 0 = fixed
W_DC = float(os.environ.get("W_DC", 200.0))
# W_NOTE: per-note multipliers on the onset shortfall (C4 G4 C5 E5 G5 Bb5 C6)
W_NOTE = [float(x) for x in os.environ.get("W_NOTE", "1,1,1,1,1,1,1").split(",")]
MC_WARP = float(os.environ.get("MC_WARP", 0.0))  # shift (cents) applied to the MC copies too
# METRIC=v2: feel_robust.feel_many2 (sound within +-100 c, pitch re trumpet, slur with
# ChatGPT's autocorrelation tracker); per copy
#   (capN2+capN4)/1000 + W_ON*sum w_n max(0, sound100_trumpet - sound100)
#   + W_PITCH*sum_n max(0, |cents_n| - PTOL)/10   (silent note: PITCH_SILENT)
METRIC = os.environ.get("METRIC", "v1")
W_PITCH = float(os.environ.get("W_PITCH", 1.0)); PTOL = float(os.environ.get("PTOL", 10.0))
PITCH_SILENT = 5.0
ROBUST_STATIC = os.environ.get("ROBUST_STATIC", "0") == "1"   # v2: dc/loud limits on all copies
DC_ALL = float(os.environ.get("DC_ALL", 1.048))
STATIC_MC = int(os.environ.get("STATIC_MC", 0))   # extra print copies scored on dc/loud only (cheap, no lip sim)


def static_worst(d):
    """max static resistance and loudness over STATIC_MC print copies (seed 4242) at the training shift."""
    rng = np.random.default_rng(4242); dc = ld = -np.inf
    for i in range(STATIC_MC):
        a, b = FR.static(FR.perturb(d, rng), f"sw{i}"); dc = max(dc, a); ld = max(ld, b)
    return dc, ld
W_RAD = float(os.environ.get("W_RAD", 0.0))       # step (mm) on the main bore radii; 0 = fixed


def copies(d):
    rng = np.random.default_rng(12345)
    return [dict(d, _warp_cents=w) for w in WARPS] + [dict(FR.perturb(d, rng), _warp_cents=MC_WARP) for _ in range(N_MC)]


# PITCH_W: per-note weight on the pitch term (owner 2026-12-21 via ChatGPT log:
# the 7th partial Bb5 is reference only -> "1,1,1,1,1,0,1" with W_NOTE "...,0,...")
PITCH_W = [float(x) for x in os.environ.get("PITCH_W", "1,1,1,1,1,1,1").split(",")]


def score2(ms):
    nom = ms[0]; T2 = FR.TRUMPET2
    def one(m):
        v = (m["capN2"] + m["capN4"]) / 1000
        v += W_ON * sum(w * max(0, t - s) for w, t, s in zip(W_NOTE, T2["sound100"], m["sound100"]))
        v += W_PITCH * sum(pw * (PITCH_SILENT if c is None else max(0, abs(c) - PTOL) / 10) for pw, c in zip(PITCH_W, m["cents"]))
        return v
    s = np.mean([one(m) for m in ms if not m.get("_static_only")])
    if ROBUST_STATIC:   # every copy (print tolerance) must meet the static limits
        dc = max(m["dc_max"] for m in ms); ld = max(m["loud_max"] for m in ms)
        return float(s + W_DC * max(0, dc - DC_ALL) + W_LOUD * max(0, ld - LOUD) + W_DC * max(0, nom["dc_max"] - DC_NOM))
    return float(s + W_DC * max(0, nom["dc_max"] - DC_NOM) + W_LOUD * max(0, nom["loud_max"] - LOUD))


def score(ms):
    if METRIC == "v2":
        return score2(ms)
    nom = ms[0]
    s = np.mean([(m["cap2"] + m["cap4"]) / 1000 + W_ON * sum(w * max(0, t - c) for w, t, c in zip(W_NOTE, TR, m["onset"]))
                 for m in ms])
    return float(s + W_DC * max(0, nom["dc_max"] - DC_NOM) + W_LOUD * max(0, nom["loud_max"] - LOUD))


def evaluate(cands):
    ds = {}
    for i, c in enumerate(cands):
        for j, d in enumerate(copies(c)):
            ds[f"c{i}_{j}"] = d
    R = (FR.feel_many2 if METRIC == "v2" else FR.feel_many)(ds, os.cpu_count())
    n = len(WARPS) + N_MC
    out = []
    for i, c in enumerate(cands):
        ms = [R[f"c{i}_{j}"] for j in range(n)]
        if STATIC_MC:      # append static-only pseudo copy carrying the worst dc/loud
            dc, ld = static_worst(c); ms = ms + [dict(ms[0], dc_max=dc, loud_max=ld, _static_only=True)]
        out.append((score(ms), R[f"c{i}_0"]))
    return out


def mutate(d, sig, rng):
    d = copy.deepcopy(d); t = d["termination"]
    for k in t:
        if k == "mpp_hole_d_mm":
            t[k] = t[k] + sig * 0.05 * rng.normal()
        elif k.endswith("_d_mm"):
            t[k] = max(1.5, t[k] + sig * STEP["d"] * rng.normal())
        elif k.endswith("_L_mm"):
            t[k] = max(5.0, t[k] + sig * STEP["L"] * rng.normal())
        elif k.endswith("_cc"):
            t[k] *= np.exp(sig * STEP["cc"] * rng.normal())
        elif k.endswith("_x"):   # position along the bore (fraction)
            t[k] = float(np.clip(t[k] + sig * 0.03 * rng.normal(), 0.05, 1.0))
        elif k.endswith("_R"):   # mesh resistance (mesh_shunt), log step
            t[k] = float(t[k] * np.exp(sig * 0.1 * rng.normal()))
        elif k.endswith("_n"):   # hole count (mpp_shunt), kept in 20..MPP_NMAX
            t[k] = float(np.clip(t[k] * np.exp(sig * 0.1 * rng.normal()), 20, MPP_NMAX))
    for k in ("mpp_hole_d_mm",):
        if k in t:
            t[k] = float(np.clip(t[k], MPP_DMIN, 1.5))
    if W_RAD:
        mr = list(d["main"])
        for j in range(len(mr) - 1):
            mr[j] = max(2.0, mr[j] + sig * W_RAD * rng.normal())
        d["main"] = mr
    if W_LEN:
        d["main"] = list(d["main"][:-1]) + [d["main"][-1] * float(np.exp(sig * W_LEN * rng.normal()))]
    return d


if __name__ == "__main__":
    best = FR.load(sys.argv[1]); out = sys.argv[2]
    best = {k: best[k] for k in ("model", "main", "termination", "chamber_r_mm", "k_tube") if k in best}
    rng = np.random.default_rng(7); sig = 1.0
    (bs, bm), = evaluate([best]); hist = [dict(gen=0, score=bs, metrics=bm)]
    print(f"gen 0 score {bs:.3f} {bm}", flush=True); t0 = time.time()
    for g in range(1, GEN + 1):
        cands = [mutate(best, sig, rng) for _ in range(LAM)]
        res = evaluate(cands); i = int(np.argmin([r[0] for r in res]))
        if res[i][0] < bs:
            best, bs, bm = cands[i], res[i][0], res[i][1]; sig *= 1.5
        else:
            sig *= 0.85
        sig = float(np.clip(sig, 0.2, 3.0)); hist.append(dict(gen=g, score=bs, sigma=sig, metrics=bm))
        if METRIC == "v2":
            ce = [None if c is None else round(c) for c in bm["cents"]]
            print(f"gen {g} score {bs:.3f} sig {sig:.2f} dc {bm['dc_max']:.4f} loud {bm['loud_max']:.1f} "
                  f"sound100 {bm['sound100']} cents {ce} capN {bm['capN2']:.0f}/{bm['capN4']:.0f} t {time.time()-t0:.0f}s", flush=True)
        else:
            print(f"gen {g} score {bs:.3f} sig {sig:.2f} dc {bm['dc_max']:.4f} loud {bm['loud_max']:.1f} "
                  f"onset {bm['onset']} cap {bm['cap2']:.0f}/{bm['cap4']:.0f} t {time.time()-t0:.0f}s", flush=True)
        r = dict(best, status="computed: 1D + one-mass lip, tolerance-aware (opt_feel_robust.py)",
                 feel_score=bs, feel_metrics=bm, history=hist,
                 settings=dict(STATIC_MC=STATIC_MC, ROBUST_STATIC=ROBUST_STATIC, DC_ALL=DC_ALL, METRIC=METRIC, W_PITCH=W_PITCH, PTOL=PTOL, W_RAD=W_RAD, W_NOTE=W_NOTE, MC_WARP=MC_WARP, W_DC=W_DC, WARPS=WARPS, W_LEN=W_LEN, W_ON=W_ON, W_LOUD=W_LOUD, N_MC=N_MC, LAM=LAM, DC_NOM=DC_NOM, LOUD=LOUD, start=os.path.basename(sys.argv[1])))
        json.dump(r, open(out, "w"), indent=1)
