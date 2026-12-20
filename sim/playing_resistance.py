"""Blowing resistance WHILE SOUNDING (owner: 息を入れた時の抵抗感が重要).

Static resistance (no lip vibration) was the only resistance target so far.
Here every instrument is PLAYED with ChatGPT's DC-aware one-mass lip
(sim/review/resistance_lip_check.simulate: quasi-steady mean-flow pressure
loss added to the 1D impedance; imported, not changed) and the mean flow
through the lips is measured while the intended note sounds.
For the same note, lip setting and mouth pressure (a matched pair: both the
trumpet and the device sound the intended partial), the playing resistance
ratio = trumpet mean flow / device mean flow (> 1: device feels heavier;
needs more pressure for the same air).  Computed, not measured.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/playing_resistance.py c08_try_g4.json ...
-> results/playing_resistance.json"""
import os, sys, json
import numpy as np
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "review")); sys.path.insert(0, HERE)
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import resistance_lip_check as RL
import opt_c07_quiet as Q7
os.chdir(_cwd)
L = RL.L
RATIOS = (.62, .67, .72, .77, .82)
PMS = (1000., 2000., 3000., 5000.)
LAB = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]


def prepare(files):
    f = np.fft.rfftfreq(L.NFFT, 1 / L.FS); f[0] = .5
    m = Q7.E.Model(f, n=140)
    RL.Z["trumpet"] = np.fft.irfft(m.zt, L.NFFT)[: L.NFFT // 2]
    RL.pt["trumpet"] = np.array([RL.R.mp(q) + RL.R.trumpet(q) for q in RL.qtab])
    names = ["trumpet"]
    for fn in files:
        ev, dcf = Q7.load(fn); n = fn.replace(".json", "")
        RL.Z[n] = np.fft.irfft(ev(m)[0], L.NFFT)[: L.NFFT // 2]
        RL.pt[n] = np.array([RL.R.mp(q) + (dcf(q) if q else 0.) for q in RL.qtab])
        names.append(n)
    return names


def job(a):
    n, i, r, pm = a
    tgt = 116.5 * i
    res = RL.simulate(n, tgt * r, pm, True)
    if res is None:
        return n, i, r, pm, None
    p, u, mx = res
    f0, rms, _ = L.analyse(p, pm)
    if f0 <= 0 or abs(1200 * np.log2(f0 / tgt)) > 100 or mx > RL.QMAX or rms < 50:
        return n, i, r, pm, None
    nt = int(round(max(1, int(.15 * f0)) * L.FS / f0))
    return n, i, r, pm, dict(q=float(u[-nt:].mean()), ac=float(rms))


if __name__ == "__main__":
    names = prepare(sys.argv[1:])
    jobs = [(n, i, r, pm) for n in names for i in range(2, 9) for r in RATIOS for pm in PMS]
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(job, jobs, chunksize=2)
    d = {(n, i, r, pm): v for n, i, r, pm, v in R}
    out = {}
    print("playing resistance = trumpet flow / device flow at same note, lip, mouth pressure (median; >1 heavier)")
    print(f"{'':12s} " + " ".join(f"{l:>5s}" for l in LAB) + "   all  | by pm 1/2/3/5 kPa | AC level dB re trumpet")
    for n in names[1:]:
        per = []; allr = []; bypm = {pm: [] for pm in PMS}; acr = []
        for i in range(2, 9):
            rr = []
            for r in RATIOS:
                for pm in PMS:
                    a, b = d[(n, i, r, pm)], d[("trumpet", i, r, pm)]
                    if a and b and a["q"] > 0 and b["q"] > 0:
                        rr.append(b["q"] / a["q"]); bypm[pm].append(b["q"] / a["q"]); acr.append(20 * np.log10(a["ac"] / b["ac"]))
            per.append(float(np.median(rr)) if rr else None); allr += rr
        out[n] = dict(per_note=per, all=float(np.median(allr)) if allr else None, n_pairs=len(allr),
                      by_pm={str(k): (float(np.median(v)) if v else None) for k, v in bypm.items()},
                      ac_level_dB=float(np.median(acr)) if acr else None)
        print(f"{n:12s} " + " ".join("  ---" if x is None else f"{x:5.2f}" for x in per) +
              f"  {out[n]['all']:.2f} (n={len(allr)}) | " + " ".join("--" if v is None else f"{v:.2f}" for v in out[n]["by_pm"].values()) +
              f" | {out[n]['ac_level_dB']:+.1f}")
    json.dump(dict(status="computed: 1D + DC-aware one-mass lip (resistance_lip_check.simulate)", results=out),
              open(os.path.join(HERE, "results/playing_resistance.json"), "w"), indent=1)
