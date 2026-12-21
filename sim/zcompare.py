"""Compare designs by how close their input impedance is to the trumpet's
(physical quantity, independent of the lip model): weighted log|Z| rms (dB)
over 150-1450 Hz and 150-3000 Hz (peak_match MODE=curve weights) and the
peak cents of partials 2..8, all at the +2.5 cent 3D shift for printed devices.
Run: python3 zcompare.py a.json b.json ... -> results/zcompare.json"""
import os, sys, json
import numpy as np
import feel_robust as FR, opt_c07_quiet as Q7
out = {}
for fmax in (1450, 3000):
    FC = np.arange(150, fmax, 1.0); zt = np.abs(Q7.E.Model(FC, n=140).zt); LZT = 20 * np.log10(zt)
    WC = np.sqrt(np.clip(zt / np.median(zt), .2, 20)); WC /= np.sqrt(np.mean(WC ** 2))
    for n in sys.argv[1:]:
        d = FR.load(n); sh = 0 if d.get("model") == "trumpet_ref" else 2.5
        z = FR.EV.z_of(FR._file(d, "zc"), FC / 2 ** (sh / 1200))
        out.setdefault(n, {})[f"rms_dB_150_{fmax}"] = float(np.sqrt(np.mean((WC * (20 * np.log10(abs(z)) - LZT)) ** 2)))
import peak_match as PM
for n in sys.argv[1:]:
    d = FR.load(n); sh = 0 if d.get("model") == "trumpet_ref" else 2.5
    pk = PM.peaks(FR.EV.z_of(FR._file(d, "zc"), PM.F / 2 ** (sh / 1200))); out[n]["cents_2_8"] = np.round(1200 * np.log2(pk / PM.PT), 1)[:7].tolist()
    print(n, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out[n].items()})
json.dump(out, open(os.path.join(FR.HERE, "results", "zcompare.json"), "w"), indent=1)
