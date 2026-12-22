"""C5 still starts +17 cents sharp on bb150f although its peaks match.  Inside
220-600 Hz, put into the TRUMPET's Z either the device's |Z| (trumpet phase)
or the device's phase (trumpet |Z|), and the opposite on the device.
One-mass lip model, v2 onset metric.  Computed only.
Run: BB_CORR=bellbox_axi_corr_bb150d.npz python3 lip_magphase.py bb150f.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import feel_robust as FR, lip_sim as L
import root_cause_band as RB
f = FR._F
if __name__ == "__main__":
    name = sys.argv[1]
    zt = L.impedance("trumpet", f); zd = FR.EV.z_of(FR._file(FR.load(name), "mp"), f / 2 ** (2.5 / 1200))
    lo, hi = [float(x) for x in os.environ.get("BAND", "220,600").split(",")]
    w = RB.w_hi(lo, 1 / 6) * (1 - RB.w_hi(hi, 1 / 6))
    mix = lambda a, b: np.exp((1 - w) * np.log(a) + w * np.log(b))   # crossfade in log
    at, pt, ad, pd = np.abs(zt), np.angle(zt), np.abs(zd), np.angle(zd)
    cases = {"trumpet": zt, "device": zd,
             "tr_mag_from_dev": mix(at, ad) * np.exp(1j * pt),
             "tr_phase_from_dev": at * np.exp(1j * ((1 - w) * pt + w * pd)),
             "dev_mag_from_tr": mix(ad, at) * np.exp(1j * pd),
             "dev_phase_from_tr": ad * np.exp(1j * ((1 - w) * pd + w * pt))}
    for k, z in cases.items():
        L._Z[k] = np.fft.irfft(z, L.NFFT)[: L.NFFT // 2]
    with Pool(os.cpu_count()) as p:
        R = p.map(FR._onset2, [(k, n) for k in cases for n in range(7)], chunksize=1)
    out = {k: dict(sound100=[0] * 7, cents=[None] * 7) for k in cases}
    for k, n, cs in R:
        out[k]["sound100"][n] = len(cs); out[k]["cents"][n] = round(float(np.median(cs) - FR.TRUMPET2["med"][n]), 1) if cs else None
    for k, v in out.items(): print(f"{k:20s} sound100 {v['sound100']} cents {v['cents']}")
    json.dump(dict(design=name, band=[lo, hi], cases=out), open(os.path.join(FR.HERE, "results", "lip_magphase_" + name.replace(".json", "") + ".json"), "w"), indent=1)
