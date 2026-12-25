"""Lip-model screen of tv2_ls.py candidates (computed): from-rest starts (feel_robust._onset2, 30 per note) on
{shift 0, shift +5 c, NMC printed copies}.  short = mean over copies of the summed shortfall re trumpet (no 7th partial);
pit = mean |cents| of the six notes.  Usage: python3 tv2_screen.py <in.jsonl> <out.jsonl> <max_cost> <limit>"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # the pool hangs with threaded BLAS
import numpy as np
from multiprocessing import Pool
import feel_robust as FR, lip_sim as L, tv2
NMC = int(os.environ.get("NMC", 2)); T2 = FR.TRUMPET2; IX = [0, 1, 2, 3, 4, 6]


def prep(d, tag, c):
    f = FR._F.copy() / 2 ** (c / 1200)
    class M: w = 2 * np.pi * f
    L._Z[tag] = np.fft.irfft(tv2.evaluate(M, d["tv"])[0], L.NFFT)[: L.NFFT // 2]


def screen(ds, pool=4):
    tags = {}
    for i, p in enumerate(ds):
        d = dict(model="tv2", tv=p); rng = np.random.default_rng(99)
        for j, (dd, c) in enumerate([(d, 0.), (d, 5.)] + [(FR.perturb(d, rng), 2.5) for _ in range(NMC)]): prep(dd, f"{i}_{j}", c); tags[f"{i}_{j}"] = i
    with Pool(pool) as P: R = P.map(FR._onset2, [(t, n) for t in tags for n in IX], chunksize=1)
    out = []
    for i in range(len(ds)):
        sh, pit, S, C = [], [], [], []
        for t in tags:
            if tags[t] != i: continue
            q = {n: cs for k, n, cs in R if k == t}; s = [len(q[n]) for n in IX]; ce = [np.median(q[n]) - T2["med"][n] if q[n] else 100. for n in IX]
            sh.append(sum(max(0, T2["sound100"][n] - v) for n, v in zip(IX, s))); pit.append(np.mean(np.abs(ce))); S.append(s); C.append(ce)
        out.append(dict(short=float(np.mean(sh)), short_max=float(max(sh)), pit=float(np.mean(pit)), sound=np.mean(S, 0).round(1).tolist(), smin=np.min(S, 0).tolist(), cents=np.mean(C, 0).round(0).tolist()))
    return out


if __name__ == "__main__":
    src, out, mc, lim = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    done = {(json.loads(l)["cfg"]["NBR"], json.loads(l)["cfg"]["VENT"], json.loads(l)["seed"], json.dumps(json.loads(l)["cfg"])) for l in open(out)} if os.path.exists(out) else set()
    R = [json.loads(l) for l in open(src)]; R = [r for r in R if r["m"]["cost"] < mc and (r["cfg"]["NBR"], r["cfg"]["VENT"], r["seed"], json.dumps(r["cfg"])) not in done]; R.sort(key=lambda r: r["m"]["cost"]); R = R[:lim]
    for r, s in zip(R, screen([r["tv"] for r in R])):
        r["lip"] = s; open(out, "a").write(json.dumps(r) + "\n")
        print(f"cost {r['m']['cost']:.2f} nbr {r['cfg']['NBR']} v {r['cfg']['VENT']} s{r['seed']} dc {r['m']['dc']:.3f} occ {r['m']['occ']:.0f} loud {r['m']['loud']:.1f} | short {s['short']:.1f} max {s['short_max']:.0f} pit {s['pit']:.1f} sound {s['sound']} min {s['smin']} c {s['cents']}", flush=True)
