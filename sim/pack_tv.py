"""Plan T layout sketch (geometry estimate only, not CAD): the main bore of a
tv.py design wound as a single-layer helix around a hollow core; the core holds
the end cavity, the side branch (wound as a small inner helix), the vent tubes
and the two muffler chambers.  Tube wall WALL mm.  Bend ratio = helix centre
radius / tube inner diameter (R/d); the acoustics of tight bends is NOT in the
1D model (ChatGPT R44: +2.7..3.5 cent at 70 mm coil radius), so R/d < 2 needs
the 3D check.  Usage: python3 pack_tv.py tvT5.json [Rc_mm ...]"""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tv
WALL = 1.5


def plan(p, Rc):
    L = p["L_mm"]; xs = np.linspace(0, L, tv.NA); ids = np.array([2 * p[f"a{i}"] for i in range(tv.NA)])
    od_max = ids.max() + 2 * WALL
    turns = L / (2 * np.pi * Rc); pitch = od_max + 1.0; H_coil = turns * pitch + od_max
    D_out = 2 * Rc + od_max; D_core = 2 * Rc - od_max - 2 * WALL           # free core diameter inside the coil
    core_A = np.pi * (D_core / 2) ** 2
    # core contents, stacked: end cavity + vent + muffler 1 + conn + muffler 2 + outlet (outlet runs along the core)
    vol = (np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] + p["muff_cc"] * 1e3 + p["muff2_cc"] * 1e3
           + sum(np.pi * (p[d] / 2 + WALL) ** 2 * p[l] for d, l in (("vent_d_mm", "vent_L_mm"), ("conn_d_mm", "conn_L_mm"), ("out_d_mm", "out_L_mm"))))
    br_od = p["b0d"] + 2 * WALL; br_vol = br_od ** 2 * p["b0L"] * 1.15
    need = vol * 1.15 + br_vol; cap = core_A * H_coil          # what does not fit in the core goes to a full-diameter end layer
    H_core = need / max(core_A, 1.0); extra = max(0.0, need - cap) / (np.pi * (D_out / 2) ** 2)
    H = H_coil + extra + 3 * WALL
    return dict(Rc_mm=Rc, bend_R_over_d=round(Rc / ids.max(), 2), tube_id_max_mm=round(float(ids.max()), 1), turns=round(turns, 1),
                outer_d_mm=round(D_out + 2 * WALL), height_mm=round(H), core_d_mm=round(D_core),
                core_needed_mm=round(H_core), end_layer_mm=round(extra, 1), envelope_cc=round(np.pi * ((D_out + 2 * WALL) / 2) ** 2 * H * 1e-3))


def plan_bundle(p, Ls):
    """Trova-like bundle: the main bore cut into N straight runs (length ~Ls) joined by tight U-bends,
    laid out on a ncol x nrow grid (pitch = largest tube OD + 0.6 mm, hex-staggered rows); the end
    cavity, closed branch, vent tubes and muffler chambers go into a strip beside the grid over the same
    height.  The best grid (smallest envelope) is returned.  Geometry estimate only, not CAD."""
    L = p["L_mm"]; xs = np.linspace(0, L, tv.NA); ids = np.array([2 * p[f"a{i}"] for i in range(tv.NA)])
    n = int(np.ceil(L / Ls)); g = ids.max() + 2 * WALL + 0.6
    H = L / n + g + 2 * WALL                                         # straight run + U-bend allowance + lids
    vol = (np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] + p["muff_cc"] * 1e3 + p["muff2_cc"] * 1e3
           + sum(np.pi * (p[d] / 2 + WALL) ** 2 * p[l] for d, l in (("vent_d_mm", "vent_L_mm"), ("conn_d_mm", "conn_L_mm"), ("out_d_mm", "out_L_mm"))))
    br_od = p["b0d"] + 2 * WALL; need = vol * 1.2 + br_od ** 2 * p["b0L"] * 1.15
    best = None
    for ncol in range(1, n + 1):
        nrow = int(np.ceil(n / ncol)); W = ncol * g + (g / 2 if nrow > 1 else 0); D = g + (nrow - 1) * g * 0.87
        strip = need / (H * W)                                       # extra depth for the chambers
        W2, D2 = W + 2 * WALL, D + strip + 3 * WALL
        env = W2 * D2 * H
        if best is None or env < best[0]: best = (env, ncol, nrow, W2, D2)
    env, ncol, nrow, W2, D2 = best
    return dict(layout="bundle", run_mm=round(L / n), runs=n, grid=f"{ncol}x{nrow}", bend_R_over_d=round((g / 2) / ids.max(), 2),
                height_mm=round(H), cross_section_mm=f"{W2:.0f}x{D2:.0f}", envelope_cc=round(env * 1e-3))


def plan_bottle(p, D=66.0):
    """Helix inside a bottle-sized cylinder of outer diameter D (a 350 ml PET bottle is ~65-66 mm x ~160 mm,
    a 500 ml one ~65 x 205 mm).  The coil pitch follows the local tube OD (+1 mm gap), so the narrow first
    part packs tighter than in plan(); the core and an end layer take the chambers as in plan().
    Returns the height needed.  Geometry estimate only, not CAD."""
    L = p["L_mm"]; xs = np.linspace(0, L, tv.NA); ids = np.array([2 * p[f"a{i}"] for i in range(tv.NA)])
    od_max = ids.max() + 2 * WALL; Rc = (D - 2 * WALL - od_max) / 2
    s = np.linspace(0, L, 400); od = np.interp(s, xs, ids) + 2 * WALL
    H_coil = np.trapezoid((od + 1.0) / (2 * np.pi * Rc), s) + od_max
    D_core = 2 * Rc - od_max - 2 * WALL; core_A = np.pi * (D_core / 2) ** 2
    vol = (np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] + p["muff_cc"] * 1e3 + p["muff2_cc"] * 1e3
           + sum(np.pi * (p[d] / 2 + WALL) ** 2 * p[l] for d, l in (("vent_d_mm", "vent_L_mm"), ("conn_d_mm", "conn_L_mm"), ("out_d_mm", "out_L_mm"))))
    br_od = p["b0d"] + 2 * WALL; need = vol * 1.15 + br_od ** 2 * p["b0L"] * 1.15
    extra = max(0.0, need - core_A * H_coil) / (np.pi * ((D - 2 * WALL) / 2) ** 2)
    H = H_coil + extra + 3 * WALL
    return dict(layout="helix in bottle", outer_d_mm=D, Rc_mm=round(Rc, 1), bend_R_over_d=round(Rc / ids.max(), 2),
                coil_mm=round(H_coil), end_layer_mm=round(extra, 1), height_mm=round(H), envelope_cc=round(np.pi * (D / 2) ** 2 * H * 1e-3),
                envelope_raw=float(np.pi * (D / 2) ** 2 * H * 1e-3))


def plan_tight(p, n=5):
    """Size estimate for a custom-printed bundle (each straight run in its own cell sized to that run's
    OD; cells side by side; chambers added at 1.2x; +10 % for outer walls/lids).  Between the
    optimistic hex estimate and the uniform-grid plan_bundle.  Geometry estimate only."""
    L = p["L_mm"]; xs = np.linspace(0, L, tv.NA); ids = np.array([2 * p[f"a{i}"] for i in range(tv.NA)])
    h = L / n; od = np.interp((np.arange(n) + .5) * h, xs, ids) + 2 * WALL
    tubes = np.sum((od + 0.6) ** 2) * (h + od.max() + 2 * WALL)
    vol = (np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] + p["muff_cc"] * 1e3 + p["muff2_cc"] * 1e3
           + sum(np.pi * (p[d] / 2 + WALL) ** 2 * p[l] for d, l in (("vent_d_mm", "vent_L_mm"), ("conn_d_mm", "conn_L_mm"), ("out_d_mm", "out_L_mm"))))
    br = (p["b0d"] + 2 * WALL + 0.6) ** 2 * p["b0L"]
    return dict(layout="tight bundle", runs=n, height_mm=round(h + od.max() + 2 * WALL), envelope_cc=round((tubes + vol * 1.2 + br) * 1.1 * 1e-3))


def plan2(p, Rc_in):
    """Two-layer helix: the narrow first part of the bore on an inner coil, the wide rest on an outer coil
    around it (same height); core inside the inner coil as in plan()."""
    L = p["L_mm"]; xs = np.linspace(0, L, tv.NA); ids = np.array([2 * p[f"a{i}"] for i in range(tv.NA)])
    s = np.linspace(0, L, 400); od = np.interp(s, xs, ids) + 2 * WALL
    best = None
    for f in np.linspace(0.2, 0.8, 61):
        k = int(f * 399); od_in = od[:k + 1].max(); od_out = od[k:].max()
        Rc_out = Rc_in + (od_in + od_out) / 2 + 1.0
        H_in = f * L / (2 * np.pi * Rc_in) * (od_in + 1.0) + od_in
        H_out = (1 - f) * L / (2 * np.pi * Rc_out) * (od_out + 1.0) + od_out
        Hc = max(H_in, H_out)
        if best is None or Hc < best[0]: best = (Hc, f, od_in, od_out, Rc_out)
    Hc, f, od_in, od_out, Rc_out = best
    D_out = 2 * Rc_out + od_out; D_core = 2 * Rc_in - od_in - 2 * WALL; core_A = np.pi * (D_core / 2) ** 2
    vol = (np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] + p["muff_cc"] * 1e3 + p["muff2_cc"] * 1e3
           + sum(np.pi * (p[d] / 2 + WALL) ** 2 * p[l] for d, l in (("vent_d_mm", "vent_L_mm"), ("conn_d_mm", "conn_L_mm"), ("out_d_mm", "out_L_mm"))))
    br_od = p["b0d"] + 2 * WALL; need = vol * 1.15 + br_od ** 2 * p["b0L"] * 1.15
    extra = max(0.0, need - core_A * Hc) / (np.pi * (D_out / 2) ** 2); H = Hc + extra + 3 * WALL
    id_in = od_in - 2 * WALL
    return dict(layout="2-layer", Rc_in_mm=Rc_in, Rc_out_mm=round(Rc_out, 1), split=round(f, 2), bend_R_over_d_inner=round(Rc_in / id_in, 2),
                outer_d_mm=round(D_out + 2 * WALL), height_mm=round(H), core_d_mm=round(D_core), end_layer_mm=round(extra, 1),
                envelope_cc=round(np.pi * ((D_out + 2 * WALL) / 2) ** 2 * H * 1e-3))


if __name__ == "__main__":
    if sys.argv[1] == "--bottle":
        p = json.load(open(os.path.join(HERE, "results", sys.argv[2])))["tv"]
        for r in [float(x) for x in sys.argv[3:]] or [66.0]: print(plan_bottle(p, r))
        sys.exit()
    if sys.argv[1] == "--bundle":
        p = json.load(open(os.path.join(HERE, "results", sys.argv[2])))["tv"]
        for r in [float(x) for x in sys.argv[3:]] or [120.0, 160.0, 220.0]: print(plan_bundle(p, r))
        sys.exit()
    if sys.argv[1] == "--two":
        p = json.load(open(os.path.join(HERE, "results", sys.argv[2])))["tv"]
        for r in [float(x) for x in sys.argv[3:]] or [18.0, 22.0, 26.0]: print(plan2(p, r))
        sys.exit()
    name = sys.argv[1]; p = json.load(open(os.path.join(HERE, "results", name)))["tv"]
    Rcs = [float(x) for x in sys.argv[2:]] or [25.0, 30.0, 38.0]
    res = [plan(p, r) for r in Rcs]
    for r in res: print(r)
    fig, axs = plt.subplots(1, len(res), figsize=(4.2 * len(res), 4.6))
    ids = np.array([2 * p[f"a{i}"] for i in range(tv.NA)]); xs = np.linspace(0, p["L_mm"], tv.NA)
    for ax, r in zip(np.atleast_1d(axs), res):
        Rc = r["Rc_mm"]; H = r["height_mm"]; Ro = r["outer_d_mm"] / 2
        ax.add_patch(plt.Rectangle((-Ro, 0), 2 * Ro, H, fill=False, lw=1.5, ls="--"))
        # helix cross-sections on both sides, tube size following the bore profile
        n = int(np.ceil(r["turns"] * 2)); s = np.linspace(0, p["L_mm"], n)
        od = np.interp(s, xs, ids) + 2 * WALL; pitch = (ids.max() + 2 * WALL + 1.0) / 2
        for k in range(n):
            x = Rc if k % 2 == 0 else -Rc; y = H - WALL - od.max() / 2 - k * pitch
            ax.add_patch(plt.Circle((x, y), od[k] / 2, fill=False, color="#8a6d10", lw=1))
            ax.add_patch(plt.Circle((x, y), od[k] / 2 - WALL, color="#c9a227", alpha=.6))
        cr = r["core_d_mm"] / 2; hc = min(r["core_needed_mm"], H - 2 * WALL)
        ax.add_patch(plt.Rectangle((-cr, WALL), 2 * cr, hc, color="#7fa7c9", alpha=.35, label="core: cavity, branch, mufflers"))
        ax.add_patch(plt.Rectangle((-6, H), 12, 18, color="gray", alpha=.5))
        ax.text(0, H + 21, "mouthpiece", ha="center", fontsize=7)
        ax.set_aspect("equal"); ax.set_xlim(-Ro - 15, Ro + 15); ax.set_ylim(-10, H + 35)
        ax.set_title(f"coil R {Rc:.0f} mm (R/d {r['bend_R_over_d']})\n~{r['outer_d_mm']} x {r['height_mm']} mm, {r['envelope_cc']} cc", fontsize=9)
        ax.set_xlabel("mm")
    np.atleast_1d(axs)[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(f"Plan T {name}: main bore {p['L_mm']:.0f} mm wound as a helix (side section, sketch only)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "..", "figures", "pack_tv.png"), dpi=150)
    json.dump(dict(design=name, status="geometry estimate only (not CAD); tight bends not in the 1D acoustics", options=res),
              open(os.path.join(HERE, "results", "pack_tv.json"), "w"), indent=1)
