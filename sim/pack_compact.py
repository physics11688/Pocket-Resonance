"""How small can a c08-family design be packaged?  (computed geometry, estimate)

Same air path, same volumes; only the folding changes.  Three layouts:
  A  current sketch (shape_sketch.py): helix around two Ø100 chambers, 2 mm gaps.
  B  helix whose inner tube wall is the chamber wall; chambers (ch1/ch2 stacked)
     fill the core; bleed/conn/outlet tubes are coiled inside the chambers.
  C  as B, but the bore is wound in two nested coils (up inside, down outside).
  D  the bore helix runs *inside* the chambers (chamber air fills the space
     around the coils; the helix passes through the ch1/ch2 divider).
Constraints (heuristic, to be checked in 3D):
  * bend ratio R/a >= BEND (default 3.5) at the widest bore (a = 10 mm)
  * each chamber's lowest internal mode >= 1.5 kHz (cylinder: D <= 134 mm,
    h <= 114 mm) so it stays a lumped volume over the playing range
  * FDM walls: tube 1.6 mm, chamber caps/dividers 2.0 mm
Usage: python3 sim/pack_compact.py [design.json] [out.png]
"""
import sys, os, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
plt.rcParams["font.family"] = "WenQuanYi Zen Hei"
HERE = os.path.dirname(os.path.abspath(__file__))
fn = sys.argv[1] if len(sys.argv) > 1 else "c12_warp.json"
fn = fn if os.path.isabs(fn) else os.path.join(HERE, "results", fn)
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "figures", "pack_compact.png")
BEND = float(os.environ.get("BEND", 3.5))
W, WC, C, FMIN = 1.6, 2.0, 343.0, 1500.0
d = json.load(open(fn)); t = d["termination"]; m = np.array(d["main"])
L = m[-1] * 1000; r = m[:-1]; s = np.linspace(0, L, 400); rs = np.interp(s / L, np.linspace(0, 1, len(r)), r)
rmax = rs.max(); od = 2 * (rmax + W)
pitch = 2 * (rs + W)                                     # adjacent turns share walls
Vch = t["chamber1_cc"] + t["chamber2_cc"]
# short tubes incl. bell-mouth (0.75d) and diffuser (3.43d), outer volume, cc
def tube_out(dd, LL):
    return np.pi * (dd / 2 + W) ** 2 * (LL + 4.18 * dd) / 1e3
Vtub = sum(tube_out(t[k + "_d_mm"], t[k + "_L_mm"]) for k in ("bleed", "conn", "outlet")) \
    + tube_out(t["absorber_d_mm"], t["absorber_L_mm"])
Dmax, Hmax = 1.841 * C / (np.pi * FMIN) * 1e3, C / (2 * FMIN) * 1e3
Vair = np.trapezoid(np.pi * rs ** 2, s) / 1e3 + Vch + sum(
    np.pi * (t[k + "_d_mm"] / 2) ** 2 * (t[k + "_L_mm"] + 4.18 * t[k + "_d_mm"]) / 1e3 for k in ("bleed", "conn", "outlet", "absorber"))
Rmin = BEND * rmax


def helix_h(Rh, frac=1.0):
    """height of a single-layer helix of radius Rh carrying `frac` of the bore"""
    return np.trapezoid(pitch, s) * frac / (2 * np.pi * Rh)


def core(Rc, H):
    """chamber volume available in a core of radius Rc, height H (two chambers, caps + divider)"""
    return np.pi * Rc ** 2 * (H - 3 * WC) / 1e3 - Vtub


def solve(kind):
    best = None
    for Rh in np.arange(Rmin, 90, 0.25):
        if kind == "B":
            Hh = helix_h(Rh) + od; Rc = Rh - rmax - W; Ro = Rh + rmax + W
        else:  # C: nested coils, inner Rh, outer Rh+od; same height
            R2 = Rh + od; Hh = np.trapezoid(pitch, s) / (2 * np.pi * (Rh + R2)) + od
            Rc = Rh - rmax - W; Ro = R2 + rmax + W
        Hc = (Vch + Vtub) * 1e3 / (np.pi * Rc ** 2) + 3 * WC
        H = max(Hh, Hc)
        hch = (H - 3 * WC) / 2
        ok = 2 * Rc <= Dmax and hch <= Hmax
        V = np.pi * Ro ** 2 * H / 1e6
        if ok and (best is None or V < best["V_L"]):
            best = dict(kind=kind, Rh=float(Rh), D=float(2 * Ro), H=float(H), V_L=float(V), core_D=float(2 * Rc),
                        chamber_h=float(hch), spare_cc=float(core(Rc, H) - Vch), helix_H=float(Hh),
                        turns=float(L / (2 * np.pi * Rh)) if kind == "B" else float(L / (2 * np.pi * (2 * Rh + od))))
    return best


# A: reproduce shape_sketch.py
R = 50.0; wall = 2.0; odA = 2 * rmax + 2 * wall; RhA = R + wall + odA / 2 + 1
HA = max(L / (2 * np.pi * RhA) * (odA + 2) + odA, Vch * 1e3 / (np.pi * R * R) + 3 * wall + 25)
A = dict(kind="A", Rh=RhA, D=2 * (RhA + odA / 2 + wall), H=HA)
A["V_L"] = np.pi * (A["D"] / 2) ** 2 * HA / 1e6
B, Cc = solve("B"), solve("C")
Vmain_out = np.trapezoid(np.pi * (rs + W) ** 2, s) / 1e3


def solve_D():
    best = None
    for Rin in np.arange(Rmin + rmax + W + 1, Dmax / 2 + 1e-9, 0.25):      # chamber inner radius
        Rh = Rin - rmax - W - 0.5
        Hh = helix_h(Rh) + od + 2 * WC
        Hv = (Vch + Vtub + Vmain_out) * 1e3 / (np.pi * Rin ** 2) + 3 * WC
        H = max(Hh, Hv); hch = (H - 3 * WC) / 2
        if hch > Hmax:
            continue
        Ro = Rin + WC; V = np.pi * Ro ** 2 * H / 1e6
        if best is None or V < best["V_L"]:
            best = dict(kind="D", Rh=float(Rh), D=float(2 * Ro), H=float(H), V_L=float(V), core_D=float(2 * Rin),
                        chamber_h=float(hch), helix_H=float(Hh), turns=float(L / (2 * np.pi * Rh)),
                        spare_cc=float(np.pi * Rin ** 2 * (H - 3 * WC) / 1e3 - Vch - Vtub - Vmain_out))
    return best


Dd = solve_D()
mat = lambda: (np.trapezoid(np.pi * ((rs + W) ** 2 - rs ** 2), s) / 1e3)     # bore walls, cc
Vshort_wall = sum(np.pi * ((t[k + "_d_mm"] / 2 + W) ** 2 - (t[k + "_d_mm"] / 2) ** 2) * (t[k + "_L_mm"] + 4.18 * t[k + "_d_mm"])
                  for k in ("bleed", "conn", "outlet", "absorber")) / 1e3
for x in (A, B, Cc, Dd):   # bore walls + short-tube walls + 3 caps/dividers over the whole footprint, PLA
    x["mass_g_PLA_est"] = float(1.24 * (mat() + Vshort_wall + 3 * np.pi * (x["D"] / 2) ** 2 * WC / 1e3))
res = dict(design=os.path.basename(fn), air_cc=float(Vair), chamber_cc=float(Vch), short_tubes_outer_cc=float(Vtub),
           bend_ratio_min=BEND, Rh_min_mm=float(Rmin), chamber_limits_mm=dict(D=float(Dmax), h=float(Hmax)),
           layouts=dict(A=A, B=B, C=Cc, D=Dd),
           notes=["estimate only: geometry, not acoustics; B/C change bend radius and chamber shape -> check with 3D FEM",
                  "mass: bore + short-tube walls + 3 full-footprint plates, PLA 1.24 g/cc, 100% infill walls; A also needs a chamber shell (not counted)"])
json.dump(res, open(os.path.join(HERE, "results", "pack_compact.json"), "w"), indent=1)
for k, x in res["layouts"].items():
    print(k, {a: (round(b, 1) if isinstance(b, float) else b) for a, b in x.items()})
print("air", round(Vair), "cc; short tubes (outer)", round(Vtub), "cc; Rh_min", Rmin)

# figure: side cross-sections to the same scale
fig, axs = plt.subplots(1, 4, figsize=(17, 5.6), sharey=True)
titles = dict(A="A 現在の目安", B="B 室を主管コイルの芯に入れる", C="C 主管を2重コイルにする", D="D 主管コイルを室の中に通す")
for a, x in zip(axs, (A, B, Cc, Dd)):
    D, H = x["D"], x["H"]
    a.add_patch(Rectangle((-D / 2, 0), D, H, fill=False, ls="--"))
    if x["kind"] == "A":
        rc = 50; h1 = t["chamber1_cc"] * 1e3 / (np.pi * rc * rc); h2 = t["chamber2_cc"] * 1e3 / (np.pi * rc * rc)
        coils = [(x["Rh"], odA + 2, odA, int(np.ceil(L / (2 * np.pi * x["Rh"]))))]
    else:
        rc = x["core_D"] / 2; h1 = h2 = x["chamber_h"]
        n = int(np.ceil(x["turns"])) + 1        # rows seen on each side of the section
        hh = x["helix_H"] - od - (2 * WC if x["kind"] == "D" else 0); pp = hh / max(n - 1, 1)   # mean local pitch
        coils = [(x["Rh"], pp, od, n)] if x["kind"] in "BD" else [(x["Rh"], pp, od, n), (x["Rh"] + od, pp, od, n)]
    a.add_patch(Rectangle((-rc, WC), 2 * rc, h1, color="#54A24B", alpha=.6))
    a.add_patch(Rectangle((-rc, 2 * WC + h1), 2 * rc, h2, color="#54A24B", alpha=.4))
    a.text(0, WC + h1 / 2, "室1", ha="center"); a.text(0, 2 * WC + h1 + h2 / 2, "室2", ha="center")
    for Rh, p, o, n in coils:
        for k in range(n):
            for sg in (-1, 1):
                a.add_patch(Circle((sg * Rh, o / 2 + k * p + (WC if x["kind"] == "D" else 0)), o / 2, color="#4C78A8", alpha=.8))
    a.set_title(f"{titles[x['kind']]}\nØ{D:.0f} × 高さ{H:.0f} mm（外形 {x['V_L']:.2f} L）", fontsize=10)
    a.set_xlim(-118, 118); a.set_ylim(-5, 175); a.set_aspect("equal"); a.axis("off")
fig.suptitle(f"収め方の比較（同じ縮尺、断面、単位mm）：中の空気は約{Vair/1000:.2f} L、曲げ半径は管の半径の{BEND}倍以上", fontsize=11)
fig.text(0.5, 0.06, "円の重なり＝隣り合う巻きが壁を共有（場所により管径が細いので実際は重ならない）。D の室1/室2の仕切りは主管が貫通する。", ha="center", fontsize=9)
fig.tight_layout(); fig.savefig(out, dpi=130); print(out)
