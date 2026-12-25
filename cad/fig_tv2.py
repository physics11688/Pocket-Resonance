"""Section drawing of the tv2 solid: horizontal cuts and one vertical cut (computed geometry).
Usage: python3 cad/fig_tv2.py <design.json> <layout.json> <out.png>"""
import sys, json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.path import Path; from matplotlib.patches import PathPatch
import cad_tv2 as C
d = json.load(open(sys.argv[1] if os.path.exists(sys.argv[1]) else os.path.join(C.ROOT, "sim/results", sys.argv[1])))["tv"]; lay = json.load(open(sys.argv[2])); body, air, rep = C.build(d, lay); H = C.H


def draw(ax, sec, col):
    v, c = [], []
    for q in sec.to_polygons(): q = np.array(q); v += list(q) + [q[0]]; c += [Path.MOVETO] + [Path.LINETO] * (len(q) - 1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), fc=col, ec="#333", lw=.4)); ax.set_aspect("equal"); ax.tick_params(labelsize=7)


xy = rep["tubes_xyz"]; fig = plt.figure(figsize=(13, 8.2)); zs = [12, 60, 120, rep["partition_z"] + 6]; lab = ["bottom bends", "middle", "upper middle", "junction c0"]
for i, z in enumerate(zs):
    ax = fig.add_subplot(2, 4, i + 1 if i < 2 else i + 3); draw(ax, body.slice(z), "#c9d3df"); ax.set_xlim(-35, 35); ax.set_ylim(-35, 35); ax.set_title(f"z = {z:.0f} mm  ({lab[i]})", fontsize=9)
for i, (p, n) in enumerate(((lay["z"][:2], "through the mouthpiece receiver"), (xy[0][:2], "through the exhaust tube t2"))):
    ax = fig.add_subplot(1, 4, 3 + i); a = np.degrees(np.arctan2(p[1], p[0])); draw(ax, body.rotate((0, 0, -a)).rotate((-90, 0, 0)).slice(0.), "#c9d3df"); ax.set_xlim(-35, 35); ax.set_ylim(*((-H - 2, 2) if ax.dataLim.y1 <= 1 else (-2, H + 2))); ax.set_title("vertical cut\n" + n, fontsize=9)
fig.suptitle(f"{os.path.basename(sys.argv[1])[:-5]}: {C.RO*2:.0f} mm dia x {H:.0f} mm   (grey = printed walls, white = air; computed geometry, not yet printed)", fontsize=10); fig.tight_layout(); fig.savefig(sys.argv[3], dpi=130)
