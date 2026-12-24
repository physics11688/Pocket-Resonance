"""Sketch of the Plan T bundle layout (pack_tv.plan_bundle): unfolded side view + cross-section.
Usage: python3 sim/pack_tv_bundle_fig.py tv_q5_es.json 5 10  -> figures/pack_tv_bundle.png (geometry sketch only)"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/home/user/pocket-resonance/sim")
import tv, pack_tv as P
name = sys.argv[1]; n = int(sys.argv[2]); RB = float(sys.argv[3])
p = json.load(open(f"/home/user/pocket-resonance/sim/results/{name}"))["tv"]
L = p["L_mm"]; xs = np.linspace(0, L, tv.NA); ids = 2 * np.array([p[f"a{i}"] for i in range(tv.NA)])
h = (L - (n - 1) * np.pi * RB) / n
fig, ax = plt.subplots(1, 2, figsize=(10, 6), gridspec_kw=dict(width_ratios=[2.2, 1]))
# side elevation: runs side by side in one plane (the real bundle folds this plane into a ~square block)
s0 = 0.0
for k in range(n):
    x = 2 * RB * k; ss = np.linspace(s0, s0 + h, 30); d = np.interp(ss, xs, ids)
    z = (-(ss - s0)) if k % 2 == 0 else (-h + (ss - s0))
    ax[0].fill_betweenx(z, x - d / 2, x + d / 2, color="#c9a227", alpha=.7, lw=0)
    s0 += h
    if k < n - 1:
        th = np.linspace(0, np.pi, 40); sb = s0 + RB * th; d = np.interp(sb, xs, ids)
        zc = -h if k % 2 == 0 else 0.0; sg = -1 if k % 2 == 0 else 1
        cx = x + RB - RB * np.cos(th); cz = zc + sg * RB * np.sin(th)
        ax[0].scatter(cx, cz, s=(d * 1.6) ** 2 / 4, color="#c9a227", alpha=.7, lw=0)
        s0 += np.pi * RB
ax[0].add_patch(plt.Rectangle((-6, 0), 12, 25, color="gray", alpha=.5)); ax[0].text(0, 28, "mouthpiece", ha="center", fontsize=8)
xe = 2 * RB * (n - 1); zend = -h if (n - 1) % 2 == 0 else 0.0
cav = p["box_d_mm"]; ax[0].add_patch(plt.Rectangle((xe - cav / 2, zend - p["box_L_mm"] if zend < -1 else zend), cav, p["box_L_mm"], color="#7fa7c9", alpha=.5))
ax[0].text(xe + cav / 2 + 3, zend - p["box_L_mm"] / 2, "end cavity\n-> vent -> mufflers\n%.0f + %.0f cc -> outlet" % (p["muff_cc"], p["muff2_cc"]), fontsize=8, va="center")
ax[0].set_aspect("equal"); ax[0].set_xlabel("mm"); ax[0].set_ylabel("mm")
ax[0].set_title(f"{name}: main bore {L:.0f} mm as {n} straight runs of {h:.0f} mm, U-bend centre radius {RB:.0f} mm\n(unfolded side view; bore width to scale, sketch only)", fontsize=9)
# cross-section of the packed bundle
r = P.plan_bundle(p, L / n + .01)
mids = (np.arange(n) + .5) * L / n; od = np.interp(mids, xs, ids) + 2 * P.WALL
ncol, nrow = (int(v) for v in r["grid"].split("x")); g = od.max() + .6
pos = [(P.WALL + g / 2 + (k % ncol) * g + (g / 2 if (k // ncol) % 2 else 0), P.WALL + g / 2 + (k // ncol) * g * .87) for k in range(n)]
W2, D2 = (float(v) for v in r["cross_section_mm"].split("x"))
for (x, y), d in zip(pos, od):
    ax[1].add_patch(plt.Circle((x, y), d / 2, color="#8a6d10", fill=False)); ax[1].add_patch(plt.Circle((x, y), d / 2 - P.WALL, color="#c9a227", alpha=.6))
ax[1].add_patch(plt.Rectangle((0, 0), W2, D2, fill=False, ls="--"))
y0 = P.WALL + g + (nrow - 1) * g * .87
ax[1].add_patch(plt.Rectangle((P.WALL, y0), W2 - 2 * P.WALL, D2 - y0 - P.WALL, color="#7fa7c9", alpha=.4))
ax[1].text(W2 / 2, (y0 + D2) / 2, "end cavity, branch, vents,\nmufflers (same height)", ha="center", va="center", fontsize=8, color="#305070")
ax[1].set_xlim(-5, W2 + 5); ax[1].set_ylim(-5, D2 + 5); ax[1].set_aspect("equal")
ax[1].set_title(f"cross-section ~{r['cross_section_mm']} mm, height {r['height_mm']} mm\n~{r['envelope_cc']} cc (estimate)", fontsize=9)
fig.tight_layout(); fig.savefig("/home/user/pocket-resonance/figures/pack_tv_bundle.png", dpi=150)
print(r)
