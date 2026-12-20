"""Re-score the slur metric with a correct low-note pitch tracker.

ChatGPT found (worklog 'ChatGPT 低音の旧スラー判定に系統誤差') that the 10 ms
zero-crossing tracker used by slur_transitions/feel_robust.capped sees only
~36 % of frames of a pure 233 Hz (C4) tone (reproduced here: 0.36), so
transitions into C4 rarely 'settle' and score the 2000 ms cap even on the
trumpet.  Here the same simulated glides are scored with both trackers:
  old : slur_glide.track(win=0.01)            (as in feel_robust.capped)
  new : review/period_glide.periodic          (ChatGPT, 30 ms normalised
        autocorrelation, 5 ms hop; imported, not changed)
Designs: trumpet, and C11/C12/C13 on the held-out conditions of
review_c12_warp.py (shifts -2,0,+1,+4,+7 c; 6 print copies seed 7 at +2.5 c).
Run: cd sim && python3 review_period_cap.py -> results/review_period_cap.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import feel_robust as FR
HERE = FR.HERE; sys.path.insert(0, os.path.join(HERE, "review"))
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import period_glide as PG
os.chdir(_cwd)
import opt_c07_quiet as Q7
L, G, T, CAP = FR.L, FR.CF.G, FR.T, FR.CAP
LABS = [f"{a}>{b}" for a, b in zip(T.LAB[:6], T.LAB[1:7])]


def setZ(tag, d):
    fn = FR._file({k: v for k, v in d.items() if k != "_warp_cents"}, tag)
    sc = 2 ** (d.get("_warp_cents", 0.0) / 1200)
    L._Z[tag] = np.fft.irfft(FR.EV.z_of(fn, FR._F / sc), L.NFFT)[: L.NFFT // 2]


def job(a):
    k, pm, up = a
    p, flt = G.simulate_glide(k, pm, up)
    old = T.transitions(G.track(p, flt, win=0.01), up)
    new = T.transitions(PG.periodic(p, flt), up)
    f = lambda tr: [min(x["settle_ms"], CAP) if x["ok"] and x["settle_ms"] is not None else CAP for x in tr]
    return k, pm, up, f(old), f(new)


if __name__ == "__main__":
    m = Q7.E.Model(FR._F, n=140)
    L._Z["trumpet"] = np.fft.irfft(m.zt, L.NFFT)[: L.NFFT // 2]
    names = {"C11": "c11_feel_b.json", "C12": "c12_warp.json", "C13": "c13_mc.json"}
    tags = ["trumpet"]
    for n, f in names.items():
        b = FR.load(f)
        for w in (-2.0, 0.0, 1.0, 4.0, 7.0):
            t = f"{n}_w{w:+.0f}"; setZ(t, dict(b, _warp_cents=w)); tags.append(t)
        rng = np.random.default_rng(7)
        for i in range(6):
            t = f"{n}_mc{i}"; setZ(t, dict(FR.perturb(b, rng), _warp_cents=2.5)); tags.append(t)
    jobs = [(k, pm, up) for k in tags for pm in (2000., 4000.) for up in (True, False)]
    with Pool(os.cpu_count()) as p:
        R = p.map(job, jobs, chunksize=1)
    rows = {}
    for k, pm, up, o, n in R:
        r = rows.setdefault(k, {})
        for nm, v in (("old", o), ("new", n)):
            r[f"{nm}{int(pm/1000)}"] = r.get(f"{nm}{int(pm/1000)}", 0) + sum(v)
            r[f"{nm}{int(pm/1000)}_{'up' if up else 'dn'}"] = v
    summ = {}
    for n in ["trumpet", *names]:
        vs = [v for k, v in rows.items() if k == n or k.startswith(n + "_")]
        summ[n] = {q: float(np.mean([v[q] for v in vs])) for q in ("old2", "old4", "new2", "new4")}
        summ[n]["n"] = len(vs)
        print(n, {q: round(x) for q, x in summ[n].items()})
    tr = rows["trumpet"]
    for q in ("2", "4"):
        for d in ("up", "dn"):
            print("trumpet", q, d, "old", tr[f"old{q}_{d}"], "new", tr[f"new{q}_{d}"])
    json.dump(dict(status="computed (1D + one-mass lip glides); new tracker = ChatGPT period_glide.periodic",
                   summary=summ, rows=rows), open(os.path.join(HERE, "results", "review_period_cap.json"), "w"), indent=1)
