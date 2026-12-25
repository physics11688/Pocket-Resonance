"""Endless search: tv2_ls.py least squares restarted from the best designs so far with random weights (computed).
Usage: python3 tv2_evo.py <worker id> <pool.jsonl> <seconds> <H_OUT list> <NT list> <NBR list> <LOUD list>"""
import os, sys, json, time, importlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
wid, pool, tmax = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]); lst = [[float(v) for v in a.split(",")] for a in sys.argv[4:8]]
RUNS = int(os.environ.get("RUNS", 8)); BX = {7: .848, 8: .868, 9: .882}[RUNS]; os.environ.update(NT="2", RUNS=str(RUNS)); import tv2, tv2_ls as S
from scipy.optimize import least_squares


def score(m, loud):
    c, h = np.array(m["cents"], float), np.array(m["dh"], float); h[-1] = min(0, h[-1]) + max(0, h[-1] - 2.5)
    return .15 * np.abs(c).sum() + np.abs(h).sum() + 60 * max(0, m["dc"] - 1.095) + .15 * max(0, m["occ"] - float(os.environ.get("OCC", -5)) - 3) + .15 * max(0, -m["need"]) + .3 * max(0, m["loud"] - loud)


if __name__ == "__main__":
    rng = np.random.default_rng([wid, int(time.time())]); t0 = time.time()
    while time.time() - t0 < tmax:
        H, NT, NBR, LO = (rng.choice(v) for v in lst); R = []
        if os.path.exists(pool): R = [json.loads(l) for l in open(pool)]
        R = [r for r in R if r["cfg"]["NT"] == NT and r["cfg"]["NBR"] <= NBR and np.all(np.isfinite(r["m"]["cents"]))]; R.sort(key=lambda r: score(r["m"], LO) + (0 if r["cfg"]["H_OUT"] == H else .5))
        env = dict(NT=int(NT), NBR=int(NBR), LOUD=LO, WPK=rng.choice([3, 4, 6, 8]), WPH=rng.choice([.7, 1, 1.5, 2]), WEX=rng.choice([.2, .3, .4, .5]), WHF=rng.choice([.2, .4, .7]), WS=rng.choice([.1, .3, .6]), SIG=rng.choice([.005, .02, .05, .1]), NPT=int(rng.choice([13, 13, 19])), C6UP=rng.choice([0, 1., 2.]), WLO=rng.choice([.35, .7, 1.2, 2]), WC4=rng.choice([1, 1.5, 2.5]), OCC=os.environ.get("OCC", "-5"), TDMAX=16, BXLO=BX, WD=200, WO=.15, DC=1.09)
        os.environ.update({k: str(v) for k, v in env.items()}); tv2.H_OUT = H; importlib.reload(S)
        lp = pool.replace("evo", "sce"); Q = [json.loads(l) for l in open(lp)] if os.path.exists(lp) else []; Q = [r for r in Q if r["cfg"]["NT"] == NT and r["cfg"]["NBR"] <= NBR]
        Q.sort(key=lambda r: r["lip"]["short"] + .3 * r["lip"]["pit"] + .7 * max(0, r["m"]["loud"] - LO) + (0 if r["cfg"]["H_OUT"] == H else 2))
        if Q and rng.random() < .55: src = Q[min(int(rng.exponential(2.)), len(Q) - 1)]["tv"]
        elif R and rng.random() < .9: src = R[min(int(rng.exponential(2.5)), len(R) - 1)]["tv"]
        else: src = json.load(open(os.path.join(S.HERE, "results", rng.choice(["tv2_b1.json", "tv2_b2.json"]))))["tv"]
        t = time.time(); seed = int(rng.integers(1, 1 << 30))
        try: r = least_squares(S.res, S.start(seed, src), bounds=(0, 1), diff_step=1e-4, max_nfev=25, x_scale="jac")
        except ValueError: continue
        p = S.dec(r.x); m = S.res(r.x, True); pk, hh = S.T.peaks(tv2.evaluate(S.T.M, p)[0]); m = {k: float(v) for k, v in m.items()}; m.update(cost=float(r.cost), cents=np.round(1200 * np.log2(pk / S.T.PT), 1).tolist(), dh=np.round(hh - S.T.HT, 2).tolist())
        cfg = {k: float(v) for k, v in env.items()}; cfg.update(H_OUT=float(H), RUNS=RUNS, VENT=0)
        with open(pool, "a") as f: f.write(json.dumps(dict(seed=seed, cfg=cfg, m=m, tv=p)) + "\n")
        print(f"w{wid} score {score(m, LO):.2f} NT{NT:.0f} NBR{NBR:.0f} H{H:.0f} dc {m['dc']:.3f} occ {m['occ']:.0f} need {m['need']:.0f} loud {m['loud']:.1f} c {m['cents']} dh {m['dh']} {time.time()-t:.0f}s", flush=True)
