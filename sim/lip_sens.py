"""Why does bb150d (input Z within 6 cents / 0.7 dB of the trumpet) start C5
+23 cents sharp in the one-mass lip model?  Counterfactuals on the TRUMPET's
own Z: scale |Z| above 120 Hz by a few tenths of a dB (DC untouched), and the
device itself with its heights restored.  7 notes x 30 settings (v2 onset
metric, FR._onset2).  Computed only.
Run: python3 lip_sens.py -> results/lip_sens.json"""
import os, json
import numpy as np
from multiprocessing import Pool
import feel_robust as FR, lip_sim as L
f = FR._F


def step(fc=120.0):
    return 1 / (1 + (fc / f) ** 8)


if __name__ == "__main__":
    zt = L.impedance("trumpet", f)
    os.environ.setdefault("BB_CORR", "bellbox_axi_corr_bb150d.npz")
    zd = FR.EV.z_of(FR._file(FR.load("bb150d.json"), "ls"), f / 2 ** (2.5 / 1200))
    s = step(); cases = {}
    for db in ((0.0,) if os.environ.get("DESIGNS") else (-1.0, -0.6, 0.0, +0.6)):
        cases[f"trumpet{db:+.1f}dB"] = zt * (1 + (10 ** (db / 20) - 1) * s)
    cases["device_nominal"] = zd
    for extra in [x for x in os.environ.get("DESIGNS", "").split(",") if x]:
        cases[extra] = FR.EV.z_of(FR._file(FR.load(extra), "ls_" + extra), f / 2 ** (2.5 / 1200))
    if not os.environ.get("DESIGNS"):
        cases["device+0.6dB"] = zd * (1 + (10 ** (0.6 / 20) - 1) * s)
    for k, z in cases.items():
        L._Z[k] = np.fft.irfft(z, L.NFFT)[: L.NFFT // 2]
    with Pool(os.cpu_count()) as p:
        R = p.map(FR._onset2, [(k, n) for k in cases for n in range(7)], chunksize=1)
    out = {k: dict(sound100=[0] * 7, cents=[None] * 7) for k in cases}
    for k, n, cs in R:
        out[k]["sound100"][n] = len(cs)
        out[k]["cents"][n] = round(float(np.median(cs) - FR.TRUMPET2["med"][n]), 1) if cs else None
    for k, v in out.items():
        print(f"{k:18s} sound100 {v['sound100']} cents {v['cents']}")
    json.dump(out, open(os.path.join(FR.HERE, "results", "lip_sens%s.json" % ("_designs" if os.environ.get("DESIGNS") else "")), "w"), indent=1)
