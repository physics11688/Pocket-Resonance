"""Per-partial input-impedance table (proposal in ChatGPT's worklog, 2026-12-21):
for partials 2,3,4,5,6,8 (7 reference only) of each design vs the trumpet:
peak frequency (cents), peak height (dB), Q (-3 dB width), and the complex Z
at the TRUMPET's peak frequency (|Z| ratio dB, phase deg).  Printed devices at
the +2.5 cent 3D shift (bellbox designs: set BB_CORR for the 3D section).
Run: python3 zpartials.py a.json ... -> results/zpartials.json"""
import os, sys, json
import numpy as np
import feel_robust as FR, opt_c07_quiet as Q7
f = np.arange(150, 1100, 0.1); PART = [2, 3, 4, 5, 6, 7, 8]


def peaks(z):
    a = np.abs(z); out = []
    for i in PART:
        s = np.where((f > 116.5 * i * .92) & (f < 116.5 * i * 1.08))[0]; j = s[np.argmax(a[s])]
        h = a[j] / np.sqrt(2); lo = hi = j
        while lo > 0 and a[lo] > h: lo -= 1
        while hi < len(a) - 1 and a[hi] > h: hi += 1
        out.append((f[j], 20 * np.log10(a[j]), f[j] / (f[hi] - f[lo]), j))
    return out


zt = Q7.E.Model(f, n=140).zt; PT = peaks(zt); res = {}
for n in sys.argv[1:]:
    d = FR.load(n); sh = 0 if d.get("model") == "trumpet_ref" else 2.5
    z = FR.EV.z_of(FR._file(d, "zp"), f / 2 ** (sh / 1200)); P = peaks(z); rows = []
    for (ft, ht, qt, jt), (fd, hd, qd, jd), i in zip(PT, P, PART):
        rows.append(dict(partial=i, cents=round(1200 * np.log2(fd / ft), 1), dB=round(hd - ht, 2), Q_ratio=round(qd / qt, 3),
                         Zratio_dB_at_trumpet_peak=round(20 * np.log10(abs(z[jt]) / abs(zt[jt])), 2),
                         phase_deg_at_trumpet_peak=round(float(np.degrees(np.angle(z[jt] / zt[jt]))), 1)))
    res[n] = rows
    print(n); [print("  ", r) for r in rows]
json.dump(dict(note="partial 7 is reference only (owner 2026-12-21)", trumpet=[dict(f=round(a, 2), dB=round(b, 2), Q=round(c, 1)) for a, b, c, _ in PT], designs=res),
          open(os.path.join(FR.HERE, "results", "zpartials.json"), "w"), indent=1)
