"""Root-cause test for the recurring weak/flat Bb5 and C6 (computed).

Every candidate (Claude C11-C22, ChatGPT TF1/TS2/R9) sounds Bb5/C6 less often
than the trumpet.  Observation (figures/root_cause_z.png): above ~1 kHz the
trumpet's |Z| is smooth (the bell radiates; no more resonances), while the
device, which has no bell, keeps a comb of resonances up to 3 kHz; the
harmonics of Bb5/C6 (1.6-1.9 kHz) land on that comb.
Counterfactual: splice impedances at FC with a 1/3-octave log crossfade
  dev_lo+tr_hi : device below FC, trumpet above
  tr_lo+dev_hi : trumpet below FC, device above
and single-peak swaps (C6/Bb5/G5 peak windows, 1/12-octave fades),
and play all 7 notes with the v2 onset scan (30 settings per note).
Run: cd sim && python3 root_cause_band.py c22.json -> results/root_cause_band.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import feel_robust as FR
import opt_c07_quiet as Q7
L = FR.L
F = FR._F


def w_hi(fc, fade=1 / 3):
    x = (np.log2(F / fc) + fade / 2) / fade
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "c22.json"
    zt = Q7.E.Model(F, n=140).zt
    zd = FR.EV.z_of(FR._file(FR.load(name), "rcb"), F / 2 ** (2.5 / 1200))
    cases = {"trumpet": zt, "device": zd}
    for fc in (1100.0, 1500.0):
        w = w_hi(fc)
        cases[f"dev_lo+tr_hi@{fc:.0f}"] = zd * (1 - w) + zt * w
        cases[f"tr_lo+dev_hi@{fc:.0f}"] = zt * (1 - w) + zd * w
    def win(a, b, fade=1 / 12):     # 1 inside [a, b], log crossfades outside
        return w_hi(a, fade) * (1 - w_hi(b, fade))
    bands = (("lt220", (20., 220.)), ("220_600", (220., 600.)), ("600_1100", (600., 1100.)), ("gt1100", (1100., 20000.)))
    if os.environ.get("BANDS") == "1":
        cases = {"trumpet": zt, "device": zd}
        for nm, (a, b) in bands:
            w = w_hi(a, 1 / 6) * (1 - w_hi(b, 1 / 6)) if a > 20 else (1 - w_hi(b, 1 / 6))
            cases[f"dev_with_tr_{nm}"] = zd * (1 - w) + zt * w
            cases[f"tr_with_dev_{nm}"] = zt * (1 - w) + zd * w
    if os.environ.get("BANDS") == "2":       # combinations of trumpet bands put into the device
        cases = {"trumpet": zt, "device": zd}
        W = {}
        for nm, (a, b) in bands:
            W[nm] = w_hi(a, 1 / 6) * (1 - w_hi(b, 1 / 6)) if a > 20 else (1 - w_hi(b, 1 / 6))
        for combo in (("lt220", "600_1100"), ("lt220", "gt1100"), ("600_1100", "gt1100"), ("lt220", "600_1100", "gt1100")):
            w = np.clip(sum(W[c] for c in combo), 0, 1)
            cases["dev_with_tr_" + "+".join(combo)] = zd * (1 - w) + zt * w
    for nm, (a, b) in (() if os.environ.get("BANDS") in ("1", "2") else (("C6pk", (875., 1010.)), ("Bb5pk", (765., 875.)), ("G5pk", (655., 765.)))):
        w = win(a, b)
        cases[f"dev_with_tr_{nm}"] = zd * (1 - w) + zt * w
        cases[f"tr_with_dev_{nm}"] = zt * (1 - w) + zd * w
    for k, z in cases.items():
        L._Z[k] = np.fft.irfft(z, L.NFFT)[: L.NFFT // 2]
    with Pool(os.cpu_count()) as p:
        R = p.map(FR._onset2, [(k, n) for k in cases for n in range(7)], chunksize=1)
    out = {k: dict(sound100=[0] * 7, cents=[None] * 7) for k in cases}
    for k, n, cs in R:
        out[k]["sound100"][n] = len(cs)
        out[k]["cents"][n] = round(float(np.median(cs) - FR.TRUMPET2["med"][n]), 1) if cs else None
    for k, v in out.items():
        print(f"{k:22s} sound100 {v['sound100']} cents {v['cents']}")
    json.dump(dict(design=name, cases=out), open(os.path.join(FR.HERE, "results", "root_cause_band%s.json" % ({"1": "_bands", "2": "_combos"}.get(os.environ.get("BANDS"), ""))), "w"), indent=1)
