"""Render the C11 3D air domain used by c11_fem3d.py (the air inside the device,
walls not drawn) -> figures/c11_3d_air.png (also writes cad/stl_c11/air_domain.stl, 6 MB, not committed)."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c11_fem3d as F, gmsh
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"; plt.rcParams["axes.unicode_minus"] = False
d = json.load(open(os.path.join(HERE, "results", "c11_feel_b.json"))); paths, cham, info = F.build(d)
gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 0)
F.geometry(paths, cham); gmsh.option.setNumber("Mesh.MeshSizeMax", 4.0); gmsh.model.mesh.generate(2)
out = os.path.join(HERE, "..", "cad", "stl_c11"); os.makedirs(out, exist_ok=True)
gmsh.write(os.path.join(out, "air_domain.stl"))
tags, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
pos = np.zeros(int(tags.max()) + 1, int); pos[tags] = np.arange(len(tags))
tri = np.concatenate([e[0].reshape(-1, 3) for e in [gmsh.model.mesh.getElements(2)[2]]]); tri = pos[tri]
gmsh.finalize()
fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(111, projection="3d")
V = xyz[tri]; z = V[:, :, 2].mean(1)
col = np.where(np.hypot(V[:, :, 0].mean(1), V[:, :, 1].mean(1)) > 52, "#4C78A8", "#F58518")
inch = [(cz := (z0 + h / 2)) for z0, h in cham]
for c in ("#4C78A8", "#F58518"):
    m = col == c
    ax.add_collection3d(Poly3DCollection(V[m], facecolor=c, edgecolor="none", alpha=.55 if c == "#F58518" else .9))
ax.set_xlim(-80, 80); ax.set_ylim(-80, 80); ax.set_zlim(0, 240); ax.set_box_aspect((160, 160, 240))
ax.view_init(18, -60); ax.set_xlabel("x mm"); ax.set_ylabel("y mm"); ax.set_zlabel("z mm")
ax.set_title(f"C11の中の空気（3次元計算に使った形）  外形の目安 Ø{info['envelope_mm']['diameter']:.0f}×{info['envelope_mm']['height']:.0f} mm\n"
             "青：主管（マウスピース側は上端）  橙：2つの部屋と、つなぐ管・出口管（巻いてある）", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "figures", "c11_3d_air.png"), dpi=130)
print("ok")
