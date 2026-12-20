"""Shape sketch of a c08-family design (computed geometry, not a CAD).
Top: the air path unrolled to scale.  Bottom: one possible packaging (bore
coiled as a helix around the two chambers) with an estimated envelope.
Usage: python3 sim/shape_sketch.py <design.json|abs> [out.png]"""
import sys, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
from matplotlib.patches import Rectangle, Circle
HERE = os.path.dirname(os.path.abspath(__file__))
fn = sys.argv[1]; fn = fn if os.path.isabs(fn) else os.path.join(HERE, "results", fn)
d = json.load(open(fn)); t = d["termination"]; m = np.array(d["main"]); R = d.get("chamber_r_mm", [50, 50])[0]
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures", "shape_sketch.png")
L = m[-1] * 1000; r = m[:-1]; h1 = t["chamber1_cc"] * 1e3 / (np.pi * R * R); h2 = t["chamber2_cc"] * 1e3 / (np.pi * R * R)
fig, ax = plt.subplots(2, 1, figsize=(11, 8.5), gridspec_kw=dict(height_ratios=[1, 1.5]))
a = ax[0]; x = 0
s = np.linspace(0, L, 200); rr = np.interp(s / L, np.linspace(0, 1, len(r)), r)
a.fill_between(s, -rr, rr, color="#4C78A8", alpha=.8); a.text(L / 2, 14, f"主管 {L:.0f} mm（内径 {2*r.min():.1f}→{2*r.max():.1f} mm）", ha="center")
x = L
def tube(x, dmm, Lmm, name, c="#F58518"):
    tot = Lmm + 4.18 * dmm
    a.add_patch(Rectangle((x, -dmm / 2), tot, dmm, color=c)); a.text(x + tot / 2, -dmm / 2 - 14, f"{name}\nØ{dmm:.1f}×{tot:.0f}", ha="center", va="top", fontsize=8)
    return x + tot
def ch(x, h, name):
    a.add_patch(Rectangle((x, -R), h, 2 * R, color="#54A24B", alpha=.8)); a.text(x + h / 2, R + 4, f"{name}\nØ{2*R:.0f}×{h:.0f}", ha="center", fontsize=8)
    return x + h
x = tube(x, t["bleed_d_mm"], t["bleed_L_mm"], "息抜き管")
x = ch(x, h1, f"室1 {t['chamber1_cc']:.0f}cc"); x = tube(x, t["conn_d_mm"], t["conn_L_mm"], "連結管")
x = ch(x, h2, f"室2 {t['chamber2_cc']:.0f}cc"); x = tube(x, t["outlet_d_mm"], t["outlet_L_mm"], "出口管")
a.annotate(f"閉じた枝管 Ø{t['absorber_d_mm']:.1f}×{t['absorber_L_mm']:.0f}", (L, 10), (L - 300, 45), arrowprops=dict(arrowstyle="->"), fontsize=8)
a.text(0, -30, "← マウスピース", fontsize=9); a.text(x, 22, "外へ（息の出口）→", fontsize=9, ha="right")
a.set_xlim(-20, x + 20); a.set_ylim(-80, 70); a.set_aspect("equal"); a.axis("off")
a.set_title("空気の通り道を伸ばした図（縮尺どおり、単位mm）")
# packaging estimate
b = ax[1]; wall = 2.0; od = 2 * r.max() + 2 * wall
Rh = R + wall + od / 2 + 1; turns = L / (2 * np.pi * Rh); pitch = od + 2; H = turns * pitch + od
Hst = h1 + h2 + 3 * wall + 25          # stack + routing layer for the short tubes
Htot = max(H, Hst); Wtot = 2 * (Rh + od / 2 + wall)
b.add_patch(Rectangle((-Wtot / 2, 0), Wtot, Htot, fill=False, ls="--"))
b.add_patch(Rectangle((-R, 5), 2 * R, h1, color="#54A24B", alpha=.7)); b.add_patch(Rectangle((-R, 5 + h1 + 3), 2 * R, h2, color="#54A24B", alpha=.7))
for k in range(int(np.ceil(turns))):
    for sgn in (-1, 1):
        b.add_patch(Circle((sgn * Rh, od / 2 + k * pitch), od / 2, color="#4C78A8", alpha=.8))
b.text(0, Htot + 6, f"外形の目安：直径約{Wtot:.0f} mm × 高さ約{Htot:.0f} mm（約{np.pi*(Wtot/2)**2*Htot/1e6:.1f} L）", ha="center")
b.text(0, 5 + h1 / 2, "室1", ha="center"); b.text(0, 5 + h1 + 3 + h2 / 2, "室2", ha="center")
b.text(Rh + od, Htot / 2, f"主管を\n約{turns:.1f}巻き", fontsize=9)
b.set_xlim(-Wtot / 2 - 40, Wtot / 2 + 60); b.set_ylim(-10, Htot + 20); b.set_aspect("equal"); b.axis("off")
b.set_title("収め方の一例（断面、主管を2つの室のまわりに巻く）")
pass
fig.tight_layout(); fig.savefig(out, dpi=130); print(out, f"W {Wtot:.0f} H {Htot:.0f} turns {turns:.2f}")
