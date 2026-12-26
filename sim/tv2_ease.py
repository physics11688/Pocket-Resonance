"""Ease-of-speaking search around a finished design (computed): the lip model itself is the objective, not the peak fit.
Every sample is a random smooth change of the bore, tubes and branch, corrected along the Jacobian so that resistance,
loudness and the six resonances land on sampled targets; then 30 starts per note on 4 copies (shifts -1, 2.5, 6 c, one
printed copy; none is a condition of review_v2.py). short = summed shortfall per copy re trumpet (no 7th partial).
Chambers stay those of the start design; rebuild them with tv2_ports.py / tv2_tune.judge before believing a result.
Usage: LOUD=-16.9 DC=1.09 python3 tv2_ease.py <design.json> <out.jsonl> <generations> <samples> [seed]"""
import os, sys, json, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); os.environ.setdefault("NT", "2"); os.environ.setdefault("NBR", "1"); os.environ.setdefault("RUNS", "8"); os.environ.setdefault("NPT", "19")
import numpy as np
from multiprocessing import Pool
import tv2, tv2_ls as S, tv2_screen as SC, feel_robust as FR
LO, DCM = float(os.environ.get("LOUD", -16.9)), float(os.environ.get("DC", 1.09)); IX = SC.IX
W = {**{f"a{i}": .2 for i in range(19)}, "L_mm": 3., "t1_d": .4, "t2_d": .3, "t1_L": 4., "t2_L": .1, "b0L": 1.5, "b0d": .8, "b0x": .003}; K = list(W); WV = np.array([W[k] for k in K])
BIAS = np.array([float(v) for v in os.environ.get("BIAS", "0,0,0,0,0,0").split(",")]); CW = float(os.environ.get("CW", .06)); CM = float(os.environ.get("CM", 0.))      # target shift of the six resonances (c); weights of the mean and the largest pitch error of the lip model
UP = float(os.environ.get("UP", .1)); LOB = np.array([-2.5 if k[0] == "a" else -2. for k in K]); HIB = np.array([UP / .2 if k[0] == "a" else 2. for k in K])


def dec(b, u): return dict(b, **{k: b[k] + W[k] * float(v) for k, v in zip(K, u)})


def met(p):
    pk, h = S.T.peaks(tv2.evaluate(S.T.M, p)[0]); g = np.zeros(len(S.T._LF)); g[S.T._IDX] = tv2.evaluate(S.T._LW, p)[1]
    return np.r_[1200 * np.log2(pk / S.T.PT), 100 * (tv2.dc_ratio(p) - 1), 3 * max(max(S.FR.LP.rel_dBA(S.T._LF, g, S.T._LM.gt, pm=q)) for q in (3000., 5000.)), h - S.T.HT]


def jac(a):
    b, y, i = a; return (met(dec(b, .2 * np.eye(len(K))[i])) - y)[:8] / .2


def make(a):
    b, m0, sd, seed, J = a; rng = np.random.default_rng(seed); n = len(K); r = rng.normal(0, 1, n); k = np.ones(3) / 3
    r[:19] = np.convolve(np.pad(r[:19], 1, "edge"), k, "valid") * 1.7; u = np.clip(m0 + sd * r, LOB, HIB); tg = np.r_[rng.normal(0, 5, 6) + rng.normal(2, 3) + BIAS * rng.uniform(0, 1.5), 100 * (DCM - 1) - rng.uniform(0, .5), 3 * (LO - rng.uniform(0, .6))]
    for it in range(4):
        y = met(dec(b, u))
        if not np.all(np.isfinite(y)): return None
        e = tg - y[:8]; e[6:] = np.minimum(e[6:], 0); u = np.clip(u + np.linalg.solve(J.T @ J + .5 * np.eye(n), J.T @ e), LOB, HIB)
    y = met(dec(b, u)); return (u, y) if np.all(np.isfinite(y)) and abs(y[:6] - tg[:6]).max() < 12 and y[6] < 100 * (DCM - 1) + .25 and y[7] < 3 * LO + .4 else None


def pit(c): return CW * np.abs(c).mean() + CM * np.abs(c).max()


def play(a):
    tag, n = a; return FR._onset2((tag, n))


def lips(ds, keep=.35):
    """racing: two copies and the notes that can fail (G4 E5 G5 C6) for all, the rest only for the best part; short = nan if stopped"""
    tags = {}; T2 = FR.TRUMPET2; FR.L._Z.clear(); N = len(ds); cnt = np.full((N, 4, 6), np.nan); c = [[[] for _ in IX] for _ in ds]
    for i, p in enumerate(ds):
        d = dict(model="tv2", tv=p)
        for j, (dd, cc) in enumerate([(d, -1.), (d, 2.5), (d, 6.), (FR.perturb(d, np.random.default_rng(1234)), 2.5)]): SC.prep(dd, f"{i}_{j}", cc); tags[f"{i}_{j}"] = (i, j)
    T = np.array([T2["sound100"][n] for n in IX], float); lost = lambda: np.nansum(np.maximum(0, T - cnt), (1, 2))
    with Pool(4) as Q:
        def run(jobs):
            for t, n, cs in Q.imap_unordered(FR._onset2, jobs, chunksize=2): (i, j), a = tags[t], IX.index(n); cnt[i, j, a] = len(cs); c[i][a] += [x - T2["med"][n] for x in cs]
        run([(f"{i}_{j}", n) for i in range(N) for j in (0, 2) for n in (1, 3, 4, 6)]); first = np.array([pit(np.array([np.median(q[a]) if q[a] else 100. for a in (1, 3, 4, 5)])) for q in c]); ok = np.argsort(lost() / 2 + first)[:max(1, int(np.ceil(keep * N)))]
        run([(f"{i}_{j}", IX[a]) for i in ok for j in range(4) for a in range(6) if np.isnan(cnt[i, j, a])])
    sh = np.full(N, np.nan); sh[ok] = lost()[ok] / 4
    return np.nanmean(cnt, 1), sh, np.array([[np.median(v) if v else 100. for v in q] for q in c])


if __name__ == "__main__":
    b = json.load(open(sys.argv[1]))["tv"]; out = sys.argv[2]; G, N = int(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 0); pool = []; t0 = time.time()
    y = met(b); s, sh, c = lips([b]); print("start", y.round(1).tolist(), "sound", s[0].round(1).tolist(), "short", sh[0], f"{time.time()-t0:.0f}s", flush=True); pool.append((sh[0] + pit(c[0]), np.zeros(len(K)))); pool += [(r['f'], np.array(r['u'])) for r in map(json.loads, open(os.environ['INIT']))] if os.environ.get('INIT') else []
    with Pool(4) as P: J = np.array(P.map(jac, [(b, y, i) for i in range(len(K))])).T
    for g in range(G):
        el = sorted(pool, key=lambda t: t[0])[:8]
        with Pool(4) as P: C = [r for r in P.imap_unordered(make, [(b, el[int(rng.integers(len(el)))][1], float(rng.choice([.15, .3, .6])), int(rng.integers(1 << 30)), J) for _ in range(N)]) if r]
        t1 = time.time(); s, sh, c = lips([dec(b, u) for u, _ in C])
        for i, (u, y) in enumerate(C):
            if np.isnan(sh[i]): continue
            f = float(sh[i] + pit(c[i])); pool.append((f, u)); open(out, "a").write(json.dumps(dict(f=f, short=float(sh[i]), sound=s[i].tolist(), cents=c[i].round(1).tolist(), y=y.round(2).tolist(), u=u.tolist())) + "\n")
        k = np.argsort([p[0] for p in pool])[:1]; i = int(np.nanargmin(sh + np.array([pit(q) for q in c]))); print(f"g{g} kept {len(C)}/{N} pool best {pool[k[0]][0]:.2f} | gen best short {sh[i]:.2f} sound {s[i].round(1).tolist()} c {c[i].round(0).tolist()} y {C[i][1].round(1).tolist()} median short {np.nanmedian(sh):.1f} {time.time()-t0:.0f}s (lips {time.time()-t1:.0f})", flush=True)
