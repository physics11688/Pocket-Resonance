"""Separate 'does it sound' from 'how sharp is it' in the onset scan.

feel_robust._onset counts a start only if the pitch is within +-50 cents of the
nominal note.  In this lip model the trumpet's own C4 plays +26..+68 cents
sharp, and f0 comes in ~6-cent steps, so a design 6 cents sharper than the
trumpet loses counts at the +50 boundary although it sounds just as often
(ChatGPT reported the same boundary flip, worklog 'C4発音の再判定').
Here every start (same 30 lip/pressure settings per note) is classified:
  sound100 : rms > 50 Pa and within +-100 cents of the intended partial
  sound50  : as feel_robust (+-50 cents)
  cents    : median pitch offset of the sound100 starts re the trumpet's median
Designs: trumpet; C11/C12/C13 on the held-out conditions of review_c12_warp.py.
Run: cd sim && python3 review_onset_pitch.py -> results/review_onset_pitch.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import feel_robust as FR
import opt_c07_quiet as Q7
from review_period_cap import setZ
L, LA = FR.L, FR.LA


def job(a):
    k, n, pm, r = a
    t = LA.TARGETS[n]
    p, _ = L.simulate(k, t * r, pm); f0, rms, _ = L.analyse(p, pm)
    return k, n, float(1200 * np.log2(max(f0, 1) / t)) if rms > 50 else None


if __name__ == "__main__":
    m = Q7.E.Model(FR._F, n=140); L._Z["trumpet"] = np.fft.irfft(m.zt, L.NFFT)[: L.NFFT // 2]
    names = {"C11": "c11_feel_b.json", "C12": "c12_warp.json", "C13": "c13_mc.json"}
    tags = ["trumpet"]
    for nm, f in names.items():
        b = FR.load(f)
        for w in (-2.0, 0.0, 1.0, 4.0, 7.0):
            t = f"{nm}_w{w:+.0f}"; setZ(t, dict(b, _warp_cents=w)); tags.append(t)
        rng = np.random.default_rng(7)
        for i in range(6):
            t = f"{nm}_mc{i}"; setZ(t, dict(FR.perturb(b, rng), _warp_cents=2.5)); tags.append(t)
    jobs = [(k, n, pm, r) for k in tags for n in range(7) for pm in (3000., 5000., 7000.) for r in FR.RAT]
    with Pool(os.cpu_count()) as P:
        R = P.map(job, jobs, chunksize=4)
    rows = {}
    for k, n, c in R:
        rows.setdefault(k, [[] for _ in range(7)])[n].append(c)
    tmed = [float(np.median([c for c in rows["trumpet"][n] if c is not None and abs(c) < 100])) for n in range(7)]
    out = {}
    for k, v in rows.items():
        out[k] = dict(sound100=[sum(c is not None and abs(c) < 100 for c in v[n]) for n in range(7)],
                      sound50=[sum(c is not None and abs(c) < 50 for c in v[n]) for n in range(7)],
                      cents=[float(np.median([c for c in v[n] if c is not None and abs(c) < 100]) - tmed[n])
                             if any(c is not None and abs(c) < 100 for c in v[n]) else None for n in range(7)])
    summ = {}
    T100 = out["trumpet"]["sound100"]
    for nm in ["trumpet", *names]:
        vs = [v for k, v in out.items() if k == nm or k.startswith(nm + "_")]
        summ[nm] = dict(sound100_min=[min(v["sound100"][n] for v in vs) for n in range(7)],
                        sound100_mean=[round(float(np.mean([v["sound100"][n] for v in vs])), 1) for n in range(7)],
                        short100_total=int(sum(max(0, t - v["sound100"][n]) for v in vs for n, t in enumerate(T100))),
                        sound50_min=[min(v["sound50"][n] for v in vs) for n in range(7)],
                        cents_mean=[round(float(np.mean([v["cents"][n] for v in vs if v["cents"][n] is not None])), 1) for n in range(7)])
        print(nm, json.dumps(summ[nm]))
    print("trumpet median offset from nominal (cents):", np.round(tmed, 0))
    json.dump(dict(status="computed (1D + one-mass lip)", trumpet_median_cents=tmed, summary=summ, rows=out),
              open(os.path.join(FR.HERE, "results", "review_onset_pitch.json"), "w"), indent=1)
