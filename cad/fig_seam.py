"""Tongue-and-groove seam (computed geometry): plan view, section, and checks. Usage: python3 fig_seam.py <design> <layout> <out.png>"""
import sys, json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.path import Path; from matplotlib.patches import PathPatch
import cad_tv2 as C
d = json.load(open(sys.argv[1] if os.path.exists(sys.argv[1]) else os.path.join(C.ROOT, "sim/results", sys.argv[1])))["tv"]; lay = json.load(open(sys.argv[2])); body, air, rep = C.build(d, lay); zs = float(lay["seam"])
lo, cap, full, col, ton, gro, info = C.seam_split(body, air, zs)


def pts(q, h=.2):
    o = []
    for t in q.to_polygons(): t = np.array(t); u = np.roll(t, -1, 0); m = np.maximum(1, (np.hypot(*(u - t).T) / h).astype(int)); o += [t[i] + (u[i] - t[i]) * k / m[i] for i in range(len(t)) for k in range(m[i])]
    return np.array(o)


def draw(ax, sec, col, label=None):
    v, c = [], []
    for q in sec.to_polygons(): q = np.array(q); v += list(q) + [q[0]]; c += [Path.MOVETO] + [Path.LINETO] * (len(q) - 1) + [Path.CLOSEPOLY]
    if v: ax.add_patch(PathPatch(Path(v, c), fc=col, ec="#333", lw=.4, label=label))


S = full.slice(zs - .02); H = [q for q in (C.CS.circle(C.RO, 256) - S).decompose() if q.area() > .1]; P = [pts(q) for q in H]; land = [min([33 - np.hypot(*a.T).max()] + [np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min() for j, b in enumerate(P) if j != i]) for i, a in enumerate(P)]
print("holes", len(H), "least land at the seam", np.round(land, 2), "| overlap lower/cap mm3", round((lo ^ cap).volume(), 3), "| parts", len(lo.decompose()), len(cap.decompose()))
tb = [ton.offset(-w, C.m3.JoinType.Round) for w in (.3, .4)]; print("tongue area kept if opened to 0.6 / 0.8 mm width:", [round(t.offset(w, C.m3.JoinType.Round).area() / ton.area(), 2) for t, w in zip(tb, (.3, .4))]); ring = []
for q, a in zip(H, P):       # is every hole surrounded by a closed tongue?  grow the hole: outside the tongue nothing may connect hole to hole
    fr = S - ton; ring.append(q)
fr = [k for k in (S - ton).decompose()]; touch = [[i for i, q in enumerate(H) if (k.offset(.05, C.m3.JoinType.Round) ^ q).area() > .001] for k in fr]; out = [(k.offset(.05, C.m3.JoinType.Round) - C.CS.circle(C.RO, 256)).area() > .1 for k in fr]; print("holes joined by a path that does not cross the tongue:", [t + (["outside"] if o else []) for t, o in zip(touch, out) if len(t) + o > 1])
fig, ax = plt.subplots(1, 2, figsize=(13, 6)); draw(ax[0], S, "#c9d3df", "printed wall"); draw(ax[0], ton, "#e08a4f", "tongue (cap) / groove (body)"); ax[0].set_xlim(-34, 34); ax[0].set_ylim(-34, 40); ax[0].legend(loc="upper right", fontsize=8); ax[0].set_title(f"seam plane z = {zs} mm")
f = lambda m: m.rotate((0, 0, -90)).rotate((-90, 0, 0)).translate((0, 0, 0))
x0 = -8.; g = lambda m: m.translate((-x0, 0, 0)).rotate((0, 0, -90)).rotate((-90, 0, 0)).slice(0.)
A, B = g(lo), g(cap); fl = A.bounds()[3] <= 1
if fl: A, B = A.scale((1, -1)), B.scale((1, -1))
draw(ax[1], A, "#c9d3df", "lower body"); draw(ax[1], B, "#e08a4f", "cap"); ax[1].set_xlim(-34, 34); ax[1].set_ylim(zs - 14, zs + 26); ax[1].set_aspect("equal"); ax[0].set_aspect("equal"); ax[1].legend(loc="lower right", fontsize=8); ax[1].set_title(f"vertical section at x = {x0:.0f} mm")
fig.suptitle("Tongue-and-groove seam, glued (computed geometry, not yet printed)", fontsize=10); fig.tight_layout(); fig.savefig(sys.argv[3], dpi=120)
