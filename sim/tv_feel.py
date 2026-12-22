"""Plan T, lip-model-in-the-loop search (owner 2026-12-22: 「実用的な設計」).
The 1D |Z| match (tv_opt.py) left G4 silent and C5 +40 c in the lip model, so
this (1+LAM) evolution strategy scores tv.py designs directly on the v2 lip
metrics of opt_feel_robust (sound within +-100 c, pitch re trumpet, capped
slur), at the +2.5 c print/bend shift plus N_MC printed copies, with
  + W_DC*max(0, dc - DC_NOM) + W_LOUD*max(0, loud - LOUD) + W_VOL*max(0, vol_cc - VOL_T).
Mutation: Gaussian on a random subset of parameters in the bounded box of
tv_opt.B (step sigma*STEP of each range; 1/5-style sigma rule).
Computed (1D + one-mass lip), not measured.
Usage: METRIC=v2 WARPS=2.5 N_MC=1 MC_WARP=2.5 W_NOTE=1,1,1,1,1,0,1 PITCH_W=1,1,1,1,1,0,1 \
       DC_NOM=1.05 LOUD=-20 python3 tv_feel.py <start.json> <out.json>"""
import os, sys, json, copy, time
import numpy as np
os.environ.setdefault("METRIC", "v2")
import opt_feel_robust as OFR, feel_robust as FR, tv, tv_opt as T

VOL_T = float(os.environ.get("VOL_T", 450)); W_VOL = float(os.environ.get("W_VOL", 0.05))
STEP = float(os.environ.get("STEP", 0.04)); PMUT = float(os.environ.get("PMUT", 0.35))
FIX = set(filter(None, os.environ.get("FIX", "").split(",")))


def mutate(d, sig, rng):
    d = copy.deepcopy(d); p = d["tv"]; keys = [k for k in p if k in T.B and k not in FIX]
    pick = [k for k in keys if rng.random() < PMUT] or [keys[rng.integers(len(keys))]]
    for k in pick:
        lo, hi = T.B[k]; p[k] = float(np.clip(p[k] + sig * STEP * (hi - lo) * rng.normal(), lo, hi))
    return d


def evaluate(cands):
    res = OFR.evaluate(cands); out = []
    for c, (s, m) in zip(cands, res):
        vol = tv.volume_cc(c["tv"]); m = dict(m, vol=vol)
        out.append((s + W_VOL * max(0, vol - VOL_T), m))
    return out


def line(g, bs, sig, bm, t0):
    ce = [None if c is None else round(c) for c in bm["cents"]]
    return (f"gen {g} score {bs:.3f} sig {sig:.2f} dc {bm['dc_max']:.4f} loud {bm['loud_max']:.1f} vol {bm['vol']:.0f} "
            f"sound100 {bm['sound100']} cents {ce} capN {bm['capN2']:.0f}/{bm['capN4']:.0f} t {time.time()-t0:.0f}s")


if __name__ == "__main__":
    src = json.load(open(sys.argv[1] if os.path.exists(sys.argv[1]) else os.path.join(tv.HERE, "results", sys.argv[1])))
    best = dict(model="tv", tv=dict(src["tv"])); out = sys.argv[2]
    rng = np.random.default_rng(int(os.environ.get("SEED", 7))); sig = 1.0; t0 = time.time()
    (bs, bm), = evaluate([best]); hist = [dict(gen=0, score=bs)]
    print(line(0, bs, sig, bm, t0), flush=True)
    for g in range(1, OFR.GEN + 1):
        cands = [mutate(best, sig, rng) for _ in range(OFR.LAM)]
        res = evaluate(cands); i = int(np.argmin([r[0] for r in res]))
        if res[i][0] < bs:
            best, bs, bm = cands[i], res[i][0], res[i][1]; sig *= 1.5
        else:
            sig *= 0.85
        sig = float(np.clip(sig, 0.2, 3.0)); hist.append(dict(gen=g, score=bs, sigma=sig))
        print(line(g, bs, sig, bm, t0), flush=True)
        json.dump(dict(best, status="computed: 1D + one-mass lip (tv_feel.py, plan T)", feel_score=bs, feel_metrics=bm,
                       history=hist, start=os.path.basename(sys.argv[1])), open(out, "w"), indent=1)
