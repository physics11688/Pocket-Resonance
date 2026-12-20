"""Root cause, part 2 (computed): peak sharpness (Q) of the device vs the trumpet,
the device-only low resonances, and which dimensions drive the loudness spread.
Run: cd sim && python3 root_cause_q.py c22.json -> results/root_cause_q.json"""
import os, sys, json
import numpy as np
import feel_robust as FR
import opt_c07_quiet as Q7
f = np.arange(60, 1400, 0.1)


def qs(z):
    a = np.abs(z); out = []
    for i in range(2, 10):
        m = np.where((f > 116.5 * i * .92) & (f < 116.5 * i * 1.08))[0]; j = m[np.argmax(a[m])]
        h = a[j] / np.sqrt(2); lo = j; hi = j
        while lo > 0 and a[lo] > h: lo -= 1
        while hi < len(a) - 1 and a[hi] > h: hi += 1
        out.append(dict(f=float(f[j]), dB=float(20 * np.log10(a[j])), Q=float(f[j] / (f[hi] - f[lo]))))
    return out


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "c22.json"
    d = FR.load(name)
    zt = Q7.E.Model(f, n=140).zt; zd = FR.EV.z_of(FR._file(d, "rq"), f / 2 ** (2.5 / 1200))
    T, D = qs(zt), qs(zd)
    print("partial  f_tr   Q_tr  Q_dev  ratio  dB_tr dB_dev")
    for i, (a, b) in enumerate(zip(T, D)):
        print(f"{i+2:7d} {a['f']:6.0f} {a['Q']:6.1f} {b['Q']:6.1f} {b['Q']/a['Q']:5.2f} {a['dB']:6.1f} {b['dB']:6.1f}")
    # device-only low peaks
    a = np.abs(zd); at = np.abs(zt); low = (f < 220)
    pk = [float(f[i]) for i in range(1, len(f) - 1) if low[i] and a[i] > a[i - 1] and a[i] >= a[i + 1] and 20 * np.log10(a[i]) > 140]
    print("device peaks below 220 Hz (>140 dB):", np.round(pk, 1), " trumpet max below 220:", round(20 * np.log10(at[low].max()), 1))
    # loudness sensitivity: d loud / d param * tolerance sigma (feel_robust.perturb model)
    base = FR.static(d, "rq0")[1]; t = d["termination"]; sens = {}
    for k in t:
        dd = json.loads(json.dumps(d)); step = .05 if k.endswith("_d_mm") else .5 if k.endswith("_L_mm") else t[k] * .01
        dd["termination"][k] += step; v = FR.static(dd, "rq1")[1]
        sig = .1 / np.sqrt(3) * 1 + 0 if False else (np.hypot(.1 / np.sqrt(3), .05) if k.endswith("_d_mm") else .5 if k.endswith("_L_mm") else t[k] * .01)
        sens[k] = dict(per_step=float(v - base), sigma_dB=float((v - base) / step * sig))
    dd = json.loads(json.dumps(d)); dd["main"] = [r + .025 for r in d["main"][:-1]] + [d["main"][-1]]
    sens["main_radii_all+0.05mm_dia"] = dict(per_step=float(FR.static(dd, "rq2")[1] - base), sigma_dB=None)
    print("loudness", round(base, 2), "dB(A); sensitivity (dB per tolerance sigma):")
    for k, v in sorted(sens.items(), key=lambda kv: -abs(kv[1]["sigma_dB"] or 0)):
        print(f"  {k:28s} {v['sigma_dB'] if v['sigma_dB'] is None else round(v['sigma_dB'], 2)}  (step {round(v['per_step'], 3)})")
    json.dump(dict(design=name, peaks_trumpet=T, peaks_device=D, device_low_peaks=pk, loud=base, loud_sens=sens),
              open(os.path.join(FR.HERE, "results", "root_cause_q.json"), "w"), indent=1)
