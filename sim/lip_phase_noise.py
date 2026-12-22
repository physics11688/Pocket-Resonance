"""How sensitive is the v2 onset metric to tiny phase changes?  Rotate the
TRUMPET's own Z phase by a constant +-1, +-2, +-4 degrees inside 220-600 Hz
(|Z| untouched).  Computed only.  Run: python3 lip_phase_noise.py"""
import os, json
import numpy as np
from multiprocessing import Pool
import feel_robust as FR, lip_sim as L, root_cause_band as RB
f = FR._F
if __name__ == "__main__":
    zt = L.impedance("trumpet", f); w = RB.w_hi(220, 1 / 6) * (1 - RB.w_hi(600, 1 / 6))
    cases = {f"tr_phase{d:+d}deg": zt * np.exp(1j * np.radians(d) * w) for d in (-4, -2, -1, 0, 1, 2, 4)}
    for k, z in cases.items():
        L._Z[k] = np.fft.irfft(z, L.NFFT)[: L.NFFT // 2]
    with Pool(os.cpu_count()) as p:
        R = p.map(FR._onset2, [(k, n) for k in cases for n in range(7)], chunksize=1)
    out = {k: dict(sound100=[0] * 7, cents=[None] * 7) for k in cases}
    for k, n, cs in R:
        out[k]["sound100"][n] = len(cs); out[k]["cents"][n] = round(float(np.median(cs) - FR.TRUMPET2["med"][n]), 1) if cs else None
    for k, v in out.items(): print(f"{k:16s} sound100 {v['sound100']} cents {v['cents']}")
    json.dump(out, open(os.path.join(FR.HERE, "results", "lip_phase_noise.json"), "w"), indent=1)
