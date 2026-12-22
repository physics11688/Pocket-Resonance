"""Plan A bell-inside-box: coarse axisymmetric 3D scan of back_L (bell inside),
box_L (front part) and box_d around a design (screens, vent, bore kept).
Score: 3D full-device weighted |Z| difference to the trumpet and the peak
cents (coarse 5 Hz grid), plus the overall length saving.  Computed only.
Usage: python3 bbin_scan.py bbin60b.json -> results/bbin_scan.json"""
import os, sys, json, copy, itertools
import numpy as np
import feel_robust as FR, bellbox as BB, bellbox_axi as AX, opt_c07_quiet as Q7
name = sys.argv[1]; d0 = FR.load(name); f = np.arange(150, 1450, 5.0); zt = Q7.E.Model(f, n=140).zt
a = np.abs(zt); W = np.sqrt(np.clip(a / np.median(a), .2, 20)); W /= np.sqrt(np.mean(W ** 2))
out = []
for back, front, bd in itertools.product((30, 45, 60), (60, 80, 100), (150, 170)):
    p = dict(BB.DEFAULT); p.update(d0["bb"]); p.update(back_L_mm=float(back), box_L_mm=float(front), box_d_mm=float(bd))
    Z3, _ = AX.section_Z(p, f * 2 ** (-2.5 / 1200)); zf = AX.full_Z(p, f * 2 ** (-2.5 / 1200), Z3)
    rms = float(np.sqrt(np.mean((W * 20 * np.log10(np.abs(zf) / a)) ** 2)))
    pk = []
    for i in (2, 3, 4, 5, 6, 8):
        s = np.where((f > 116.5 * i * .92) & (f < 116.5 * i * 1.08))[0]
        pk.append(round(float(np.degrees(np.angle(np.sum(np.abs(zt[s]) * zf[s] / zt[s])))), 1))
    row = dict(back_L_mm=back, box_L_mm=front, box_d_mm=bd, rms_dB=round(rms, 3), phase_near_peaks_deg=pk,
               box_cc=round(np.pi * (bd / 2) ** 2 * (back + front) / 1000), length_saved_mm=back)
    print(row, flush=True); out.append(row)
json.dump(dict(design=name, rows=out), open(os.path.join(FR.HERE, "results", "bbin_scan.json"), "w"), indent=1)
