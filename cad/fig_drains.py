"""Section through the two plugged drains (computed geometry). Usage: python3 fig_drains.py <design> <layout> <out.png>"""
import sys, json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.path import Path; from matplotlib.patches import PathPatch
import cad_tv2 as C
d = json.load(open(sys.argv[1] if os.path.exists(sys.argv[1]) else os.path.join(C.ROOT, "sim/results", sys.argv[1])))["tv"]; body, air, rep = C.build(d, json.load(open(sys.argv[2])))


def draw(ax, sec, col, label):
    v, c = [], []
    for q in sec.to_polygons(): q = np.array(q); v += list(q) + [q[0]]; c += [Path.MOVETO] + [Path.LINETO] * (len(q) - 1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), fc=col, ec="#333", lw=.5, label=label))


fig, ax = plt.subplots(1, 2, figsize=(12, 5.2))
for a, q, n in zip(ax, rep["drains"], ("drain 1: first bottom bend of the bore", "drain 2: floor of the muffler chamber c1")):
    pl = C.plug(q).rotate((0, -90, 0)).translate((q["skin"] + 4 - q["tip"], 0, 0)).rotate((0, -q["up"], 0)).translate((q["tip"], 0, 0)); M = body.translate((-q["x"], -q["y"], -q["z"])).rotate((0, 0, -q["az"]))
    f = lambda m: m.rotate((-90, 0, 0)).slice(0.); S = [f(M), f(pl)]; flip = S[0].bounds()[3] <= 5
    if flip: S = [k.scale((1, -1)) for k in S]
    draw(a, S[0], "#c9d3df", "printed body"); draw(a, S[1], "#e08a4f", "soft plug"); a.set_xlim(q["skin"] - 32, q["skin"] + 6); a.set_ylim(-5, 22); a.set_aspect("equal"); a.set_title(n, fontsize=10); a.set_xlabel("mm"); a.legend(loc="upper left", fontsize=8)
fig.suptitle("Plugged drains, vertical sections (white = air; computed geometry, not yet printed)", fontsize=10); fig.tight_layout(); fig.savefig(sys.argv[3], dpi=130)
