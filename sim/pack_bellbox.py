"""Plan A, step 2: rough layout of a bellbox design (pocket-trumpet style).
The straight end of the bell (from radius BEND_R_MM outwards) points into the
box; everything narrower (leadpipe, cylinder, the narrow bell) is wound in a
flat oval of LOOPS loops (stacked across the width) beside the bell, inside the box's height.  Geometry
only (not CAD); bends kept at centre-line radius >= 2.5 x tube diameter.
Usage: python3 pack_bellbox.py bb150h.json -> figures/pack_bellbox.png, results/pack_bellbox.json"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feel_robust as FR, bellbox as BB, bellbox_axi as AX
BEND_R_MM = float(os.environ.get("BEND_R_MM", 15.0)); WALL = 2.0; LOOPS = int(os.environ.get("LOOPS", 4))

if __name__ == "__main__":
    name = sys.argv[1]; p = dict(BB.DEFAULT); p.update(FR.load(name)["bb"])
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1); B = r1 * x0 ** eps
    xs = np.linspace(0, Lb, 3001); r = B / (x0 + Lb - xs) ** eps
    xm = xs[np.argmax(r > p["mouth_mm"] * 5e-4) - 1]; xb = xs[np.argmax(r > BEND_R_MM * 1e-3)]
    straight = (xm - xb) * 1e3                                  # bell part kept straight (mm)
    wound = (0.24 + 0.62 + p["tune_L_mm"] * 1e-3 + xb) * 1e3 + 90   # + mouthpiece ~90 mm
    Rb = p["box_d_mm"] / 2 + WALL; Lbox = p["box_L_mm"] + 2 * WALL
    # LOOPS-loop flat oval beside the bell: loop height h_loop, end radius 30 mm
    r_end = 30.0; per = lambda s: 2 * s + 2 * np.pi * r_end
    s_len = (wound / LOOPS - 2 * np.pi * r_end) / 2             # straight run of each loop
    bk = p.get("back_L_mm", 0.0)                                # bell end inserted into the box
    length = max(straight, s_len + 2 * r_end + bk) + Lbox
    muff_L = (p["muff_cc"] + p["muff2_cc"]) * 1e3 / (np.pi * (Rb - WALL) ** 2)   # muffler as a disc behind the box
    total_L = length + muff_L + 2 * WALL
    env = dict(loops=LOOPS, length_mm=round(total_L), height_mm=round(2 * Rb), width_mm=round(2 * Rb),
               bell_straight_mm=round(straight), wound_tube_mm=round(wound), loop_straight_mm=round(s_len),
               box_d_mm=p["box_d_mm"], box_L_mm=p["box_L_mm"], muffler_L_mm=round(muff_L),
               envelope_L=round(total_L * (2 * Rb) ** 2 * 1e-6, 2))
    print(env)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    zb = (xs[(xs >= xb) & (xs <= xm)] - xm) * 1e3; rbz = r[(xs >= xb) & (xs <= xm)] * 1e3
    x_mouth = length - Lbox
    ax.fill_between(zb + x_mouth, -rbz, rbz, color="#c9a227", alpha=.8, label="bell (straight part)")
    ax.add_patch(plt.Rectangle((x_mouth - bk, -Rb), Lbox + bk, 2 * Rb, fill=False, lw=2, label="absorbing box (mesh screens dotted)"))
    if bk > 0:
        ax.annotate(f"bell inserted {bk:.0f} mm", (x_mouth - bk / 2, Rb - 4), (x_mouth - bk - 95, Rb - 20), fontsize=7, arrowprops=dict(arrowstyle="->", lw=.6))
    ax.annotate("vent ring -> muffler", (x_mouth + 1, -Rb + 2), (x_mouth + 20, -Rb - 8), fontsize=7, arrowprops=dict(arrowstyle="->", lw=.6))
    for i in range(BB.NS):
        zz = x_mouth + WALL + (i + 1) * p["box_L_mm"] / (BB.NS + 1); ax.plot([zz, zz], [-Rb + WALL, Rb - WALL], ":", c="gray")
    ax.add_patch(plt.Rectangle((length, -Rb), muff_L + 2 * WALL, 2 * Rb, fill=False, lw=1.5, ls="--", label="muffler"))
    for k, y in enumerate([-Rb + 22]):
        x1 = x_mouth - bk - s_len - 2 * r_end - 3; ax.add_patch(matplotlib.patches.FancyBboxPatch((x1, y - 9), s_len + 2 * r_end, 18,
                                                  boxstyle="round,pad=0,rounding_size=9", fill=False, color="#8a6d10", lw=1.5))
    ax.set_aspect("equal"); ax.set_xlabel("mm"); ax.set_title(f"Plan A {name}: envelope ~{env['length_mm']} x {env['height_mm']} x {env['width_mm']} mm (sketch; tube wound in {LOOPS} loops beside the bell)", fontsize=9)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8); ax.set_xlim(-10, total_L + 10); ax.set_ylim(-Rb - 10, Rb + 10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "figures", "pack_bellbox.png"), dpi=150)
    json.dump(dict(design=name, status="geometry estimate only", **env), open(os.path.join(HERE, "results", "pack_bellbox.json"), "w"), indent=1)
