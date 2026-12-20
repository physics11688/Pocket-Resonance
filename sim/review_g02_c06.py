"""Run ChatGPT's g02 retention test (sim/review/g02_retention.py, imported, not
changed) with Claude's C06 low-resistance candidates added (Z and mean-flow
loss from opt_c04_feel.evaluate/dc with the candidate's chamber radius).
Computed (1D one-mass lip with quasi-steady DC correction), not measured.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/review_g02_c06.py c06_try_b.json ...
-> results/g02_c06.json"""
import os, sys, json
import numpy as np
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "review")); sys.path.insert(0, HERE)
os.chdir(os.path.join(HERE, "review"))
import g02_retention as G
import opt_c04_feel as C

if __name__ == "__main__":
    files = sys.argv[1:]
    G.prepare([])                                  # trumpet, C04, C02-NF-CAD (C04 uses CH_R=21)
    f = np.fft.rfftfreq(G.LC.L.NFFT, 1 / G.FS); f[0] = .5
    m = C.E.Model(f, n=140)
    names = list(G.BASE)
    for fn in files:
        r = json.load(open(os.path.join(HERE, "results", fn)))
        C.CH_R = r.get("chamber_r_mm", 21.0)
        p = np.array(r["main"]); t = np.array(list(r["termination"].values()))
        z, _ = C.evaluate(m, p, t, n=160)
        n = fn.replace(".json", "").replace("_try", "")
        G.LC.Z[n] = np.fft.irfft(z, G.LC.L.NFFT)[:G.LC.L.NFFT // 2]
        G.LC.pt[n] = np.array([G.F.S.R.mp(q) + (C.dc(p, t, q) if q else 0.) for q in G.F.Q])
        names.append(n)
    jobs = [(n, i, rr, pm, d, 50, .25) for n in names for i, rr, pm in G.STARTS for d in (-1, 1)]
    with mp.get_context("fork").Pool(4) as pool:
        rows = list(pool.imap(G.run, jobs, chunksize=1))
    key = lambda r: (r["partial"], r["pm"], r["direction"])
    common = set.intersection(*[{key(r) for r in rows if r["name"] == n and r["valid"]} for n in G.BASE])
    out = {}
    for n in names:
        rr = [r for r in rows if r["name"] == n and r["valid"] and key(r) in common]
        out[n] = dict(valid=sum(r["name"] == n and r["valid"] for r in rows), common_n=len(rr),
                      median_mode_cent=float(np.median([r["retained_mode_cent"] for r in rr])) if rr else None,
                      median_pitch_30cent=float(np.median([r["retained_pitch_30cent"] for r in rr])) if rr else None,
                      dc_Pa_at_0p2Lps=float(np.interp(2e-4, G.F.Q, G.LC.pt[n])))
        print(n, out[n])
    json.dump(dict(status="computed 1D screening; g02_retention.py unchanged", summary=out),
              open(os.path.join(HERE, "results/g02_c06.json"), "w"), indent=1)
