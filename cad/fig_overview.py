"""READMEの図を作る: 3Dの外観・断面・空気の通り道(overview.png)と寸法図(dimensions.png)。計算形状。
Usage: cd cad; python3 fig_overview.py tv2_s3.json ../sim/results/layout_tv2_s3.json tv2_s3     (pyvistaが必要)"""
import sys, os, json
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import pyvista as pv, cad_tv2 as C
from matplotlib.path import Path; from matplotlib.patches import PathPatch, Circle, Rectangle
plt.rcParams["font.family"] = ["WenQuanYi Zen Hei", "DejaVu Sans"]; pv.OFF_SCREEN = True
p = json.load(open(os.path.join(C.ROOT, "sim/results", sys.argv[1])))["tv"]; lay = json.load(open(sys.argv[2])); out = sys.argv[3]; H, RO = C.H, C.RO; d0 = float(lay.get("rec_d0", C.REC_D0))
body, air, rep = C.build(p, lay); k = {}; C.build(p, lay, keep=k); c0, c1 = k["c0"], k["c1"]
t = np.linspace(0, 1, 1000); P, _ = C.Q.path(np.array(lay["z"]), int(p["runs"]), np.clip(t, 0, 1 - 1e-12)); a = C.tv2.radii(p); bore = C.sweep(P, np.interp(t, np.linspace(0, 1, len(a)), a), 48) + C.cyl(P[0, 0], P[0, 1], H - C.REC, H, 5.05, 5.35)
T = [C.cyl(x, y, z0, z1, r) for x, y, z0, z1, r in rep["tubes_xyz"]]; plugs = [C.rod(d["x"], d["y"], d["z"], d["az"], d["tip"], d["skin"] + 4, C.DR, C.DR2, d["up"]) + C.rod(d["x"], d["y"], d["z"], d["az"], d["skin"], d["skin"] + 4, 3.2, 3.2, d["up"]) for d in rep["drains"]]
COL = dict(bore="#2a78d6", branch="#7a5cc0", c0="#e8a020", c1="#3a9d5d", ex="#d0504a", body="#d5dde6", plug="#d9773a")


def mesh(M): q = M.to_mesh(); f = np.asarray(q.tri_verts); return pv.PolyData(np.asarray(q.vert_properties)[:, :3].astype(float), np.c_[np.full(len(f), 3), f].ravel())


def shot(items, view, up=(0, 0, 1), scale=98.):
    pl = pv.Plotter(off_screen=True, window_size=(1000, 1700)); pl.set_background("white")
    for M, c, o in items: pl.add_mesh(mesh(M), color=c, opacity=o, smooth_shading=True, split_sharp_edges=True, feature_angle=35, specular=.1, ambient=.38, diffuse=.75)
    v = np.array(view, float); v /= np.linalg.norm(v); f = np.array([0, 0, H / 2]); pl.camera_position = [tuple(f + 600 * v), tuple(f), up]; pl.enable_parallel_projection(); pl.camera.parallel_scale = scale; pl.enable_anti_aliasing("ssaa"); im = pl.screenshot(return_img=True); pl.close(); return im


parts = [(bore, COL["bore"], 1.), (T[2], COL["branch"], 1.), (c0, COL["c0"], 1.), (T[1], COL["c0"], 1.), (c1, COL["c1"], .35), (T[0], COL["ex"], 1.)]
pl_ = [(q, COL["plug"], 1.) for q in plugs]; cx = 15.9; cut = body.trim_by_plane((0, -1, 0), -cx)
ims = [shot([(body, COL["body"], 1.)] + pl_, (.55, -1., .42)), shot([(cut, COL["body"], 1.)], (.35, 1., .3)), shot([(C.cyl(0, 0, 0, H, RO), "#9aa5b1", .10)] + parts, (-.85, 1., .3))]
fig, ax = plt.subplots(1, 3, figsize=(13.5, 8.6))
for q, im, s in zip(ax, ims, ("外観（一体印刷。だいだい色は水抜きの栓）", "縦に切った所", "中の空気の通り道だけを表示")): q.imshow(im); q.set_axis_off(); q.set_title(s, fontsize=13)
h = [Rectangle((0, 0), 1, 1, color=COL[n]) for n in ("bore", "branch", "c0", "c1", "ex")]; fig.legend(h, ["① 折りたたんだ管（長さ約1.2 m）", "② 枝管（行き止まり）", "③ 小部屋と連絡管", "④ 消音室", "⑤ 排気管（底へ抜ける）"], loc="lower center", ncol=5, fontsize=11, frameon=False)
fig.suptitle(f"Pocket Resonance {os.path.basename(out)[4:]}   直径66 mm × 高さ164 mm（計算形状・未印刷）", fontsize=15); fig.tight_layout(rect=(0, .04, 1, .98)); fig.savefig(os.path.join(out, "overview.png"), dpi=110); plt.close(fig)

# ---- dimensions
def draw(ax, sec, col="#c9d3df"):
    v, c = [], []
    for q in sec.to_polygons(): q = np.array(q); v += list(q) + [q[0]]; c += [Path.MOVETO] + [Path.LINETO] * (len(q) - 1) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(v, c), fc=col, ec="#333", lw=.6))


def dim(ax, a, b, s, off=(0, 0), rot=0, gap=0.):
    a, b, o = np.array(a, float), np.array(b, float), np.array(off, float)
    for q in (a, b): ax.plot(*np.array([q, q + o * 1.08]).T, color="#777", lw=.6)
    ax.annotate("", b + o, a + o, arrowprops=dict(arrowstyle="<->", lw=.9, shrinkA=0, shrinkB=0)); ax.text(*((a + b) / 2 + o + (0, gap)), s, ha="center", va="center", rotation=rot, fontsize=10, bbox=dict(fc="white", ec="none", pad=1.2))


fig = plt.figure(figsize=(13.5, 9.2)); g = fig.add_gridspec(2, 3, width_ratios=(1.15, 1, 1)); x0, y0 = lay["z"][:2]; e = rep["tubes_xyz"][0]
A = fig.add_subplot(g[:, 0]); an = np.degrees(np.arctan2(y0, x0)); sec = body.rotate((0, 0, -an)).rotate((-90, 0, 0)).slice(0.); s = -1 if sec.bounds()[1] < -1 else 1; sec = sec.scale((1, s)); draw(A, sec); rr = float(np.hypot(x0, y0))
dim(A, (-RO, H), (RO, H), "直径 66", (0, 9)); dim(A, (-RO, 0), (-RO, H), "164", (-9, 0), 90); dim(A, (RO, H - C.REC), (RO, H), "差込口の深さ 24", (9, 0), 90); A.set_xlim(-50, 50); A.set_ylim(-8, 182); A.set_title("マウスピース差込口を通る縦断面", fontsize=12)
B = fig.add_subplot(g[0, 1]); draw(B, body.slice(H - .05)); dim(B, (x0 - d0 / 2, y0), (x0 + d0 / 2, y0), f"直径 {d0:.1f}（入口）", (0, -13), gap=-4.); B.set_title("上の面（ここにマウスピースを差す）", fontsize=12)
D = fig.add_subplot(g[0, 2]); draw(D, body.slice(.05)); D.set_title("底の面（上から透かして見た向き）", fontsize=12); dim(D, (e[0] - e[4], e[1]), (e[0] + e[4], e[1]), f"排気口 直径 {2*e[4]:.1f}", (0, -13), gap=-4.)
E = fig.add_subplot(g[1, 1]); draw(E, body.slice(60.)); E.set_title("高さ60 mmの横断面", fontsize=12)
F = fig.add_subplot(g[1, 2]); draw(F, body.slice(4.)); F.set_title("高さ4 mmの横断面と水抜きの栓", fontsize=12)
for d, q, n in zip(rep["drains"], plugs, ("水抜き1（管）", "水抜き2（消音室）")):
    draw(F, q.slice(4. if q.slice(4.).area() > 5 else 3.5), COL["plug"]); u = np.radians(d["az"]); w = np.array([d["x"] + np.cos(u) * (d["skin"] + 4), d["y"] + np.sin(u) * (d["skin"] + 4)]); F.annotate(n, w, w + ((-4, -22) if w[1] < 0 else (0, 6)), ha="center", va="center", fontsize=10)
for q in (B, D, E, F): q.add_patch(Circle((0, 0), RO, fill=False, ec="#333", lw=1)); q.set_xlim(-46, 46); q.set_ylim(-46, 46)
for q in fig.axes: q.set_aspect("equal"); q.set_axis_off()
fig.suptitle(f"Pocket Resonance {os.path.basename(out)[4:]} 寸法図   単位 mm   灰色＝樹脂、白＝空気（計算形状・未印刷）", fontsize=14); fig.tight_layout(rect=(0, 0, 1, .97)); fig.savefig(os.path.join(out, "dimensions.png"), dpi=110)
