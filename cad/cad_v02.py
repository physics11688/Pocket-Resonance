"""
C02 (closed-pipe v0.2) printable CAD + air-domain export for 3D acoustic checks.

The flaring bore of sim/results/v02_bore.json (radius vs. acoustic length,
6-point piecewise-linear, ~8.4 -> 18 mm diameter over 1.38 m) is wound into a
descending helix with VARIABLE pitch: each turn is placed just below the one
above it with a fixed wall between them, so the narrow upper turns are
packed tightly and the wide lower turns get more height.  The closed end is at
the bottom; the inertive bleed leaves the end face, runs inward and climbs as
a small helix through the core into the muffler chamber (as v0.1), which is
closed by a lid with a foam pocket and 7 outlet holes.

Channel cross-sections are 45-degree teardrops of the same area as the model
circle (prints upright without support).  Acoustic length is measured along
the swept centre line from the shank tip (bottom of the receiver).

Outputs (cad/stl_v02/):
  body.stl, lid.stl                 printable parts
  air_domain.stl                    bore + bleed + chamber air (for 3D FEM/BEM)
  centerline.csv                    s[mm], x, y, z, r_model[mm] of the main bore
  design.json                       parameters, dimensions, checks

Usage:  python3 cad/cad_v02.py
"""
import os, sys, json
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from cad import teardrop_profile, sweep          # reuse v0.1 helpers  # noqa: E402

X = json.load(open(os.path.join(ROOT, "sim/results/v02_bore.json")))["x"]
NCTRL = 6

P = dict(
    helix_R=36.0,          # main helix centre-line radius, mm
    turn_wall=2.0,         # min wall between neighbouring turns, mm
    wall=3.0,              # min outer wall, mm
    first_slope=0.06,      # descent per arc length where no turn lies above
    rec_top_d=10.70, rec_taper=0.05, rec_depth=28.0,   # Bb trumpet MP receiver
    entry_cone=10.0,       # shank tip (r 4.4) -> bore start, as in the 1D model
    shank_exit_r=4.4,
    bend_R=14.0,           # receiver -> helix bend radius (centre line)
    bleed_helix_R=11.0,
    ch_d=42.0, ch_L=72.0,  # muffler chamber (same as model)
    lid_plug=8.0, fit_clear=0.20,
    hole_d=2.5, n_hole=7,
    seg=40,
)


def r_model(s_mm):
    """model bore radius (mm) at acoustic distance s from the bore start."""
    L = X[NCTRL] * 1e3
    return np.interp(np.clip(s_mm, 0, L), np.linspace(0, L, NCTRL), X[:NCTRL])


def extents(r):
    """(below, above) the centre line of a teardrop of equivalent radius r."""
    extra = (1 - np.pi / 4) / np.pi
    rr = r / np.sqrt(1 + extra)
    return rr, rr * np.sqrt(2)


def build():
    R = P["helix_R"]
    L_bore = X[NCTRL] * 1e3
    bd, bL = X[NCTRL + 1], X[NCTRL + 2]
    rec_bot_r = (P["rec_top_d"] - P["rec_taper"] * P["rec_depth"]) / 2

    # ---------------- receiver + entry cone + bend (vertical -> tangential)
    slope0 = P["first_slope"]
    Rb = P["bend_R"]
    phi_end = np.pi / 2 - np.arctan(slope0)
    yb = -Rb * (1 - np.cos(phi_end))
    pts, rad, sac = [], [], []                 # sac: acoustic s (mm, <0 = receiver)
    for s in np.linspace(0, P["rec_depth"], 25):
        pts.append([R, yb, -s]); rad.append((P["rec_top_d"] - P["rec_taper"] * s) / 2)
        sac.append(s - P["rec_depth"] - P["entry_cone"])
    z0 = -P["rec_depth"]
    for s in np.linspace(0, P["entry_cone"], 11)[1:]:
        pts.append([R, yb, z0 - s])
        rad.append(np.interp(s, [0, 1.0, P["entry_cone"]], [rec_bot_r, P["shank_exit_r"], r_model(0)]))
        sac.append(s - P["entry_cone"])
    zb = z0 - P["entry_cone"]
    for ph in np.linspace(0, phi_end, 40)[1:]:
        sa = Rb * ph
        pts.append([R, yb + Rb * (1 - np.cos(ph)), zb - Rb * np.sin(ph)])
        rad.append(r_model(sa)); sac.append(sa)
    s = Rb * phi_end

    # ---------------- variable-pitch helix, marched in theta
    dth = 0.02
    nturn = int(round(2 * np.pi / dth))
    th, z = [0.0], [pts[-1][2]]
    S = [s]
    while S[-1] < L_bore:
        i = len(th)
        r_here = r_model(S[-1])
        z_next = z[-1] - slope0 * R * dth
        if i >= nturn:                          # the turn above this point
            below_up, _ = extents(r_model(S[i - nturn]))
            _, above_here = extents(r_here + 0.3)
            z_next = min(z_next, z[i - nturn] - below_up - above_here - P["turn_wall"])
        ds = np.hypot(R * dth, z_next - z[-1])
        th.append(th[-1] + dth); z.append(z_next); S.append(S[-1] + ds)
    th, z, S = map(np.array, (th, z, S))
    # trim to exact length
    k = np.searchsorted(S, L_bore)
    f = (L_bore - S[k - 1]) / (S[k] - S[k - 1])
    th_e = th[k - 1] + f * (th[k] - th[k - 1]); z_e = z[k - 1] + f * (z[k] - z[k - 1])
    th, z, S = np.r_[th[:k], th_e], np.r_[z[:k], z_e], np.r_[S[:k], L_bore]
    hel = np.c_[R * np.cos(th), R * np.sin(th), z]
    pts += hel[1:].tolist(); rad += r_model(S[1:]).tolist(); sac += S[1:].tolist()
    main = np.array(pts); rad = np.array(rad); sac = np.array(sac)
    E = main[-1]
    r_end = rad[-1]

    # ---------------- bleed: inward from the closed end, then small helix up
    br = bd / 2
    Rb2 = P["bleed_helix_R"]
    # start just inside the end face (overlap), go radially inward to Rb2
    u = np.array([np.cos(th_e), np.sin(th_e), 0.0])
    tang = np.array([-np.sin(th_e), np.cos(th_e), 0.0])
    start = E - tang * (r_end * 0.5)           # inside the end of the bore
    radial = R - Rb2
    seg1 = np.array([start - u * t for t in np.linspace(0, radial, 25)])
    seg1[:, 2] = E[2]
    s_b1 = radial                               # acoustic length counted from the end face
    # small helix, climbing so that it ends exactly at the chamber floor
    # (chamber of the model length ch_L directly under the lid plug, top face z=0)
    rem = bL - s_b1
    zfloor = -P["lid_plug"] - P["ch_L"]
    rise = zfloor - br - E[2]
    if not 0 < rise < rem:
        raise SystemExit(f"bleed cannot reach chamber floor: rise {rise:.1f} mm, length {rem:.1f} mm")
    sl = rise / np.sqrt(rem**2 - rise**2)          # dz per unit horizontal arc
    dthb = rem / (Rb2 * np.sqrt(1 + sl**2))
    tb = np.linspace(0, dthb, max(40, int(dthb / 0.05)))
    a0 = th_e
    seg2 = np.c_[Rb2 * np.cos(a0 + tb), Rb2 * np.sin(a0 + tb), E[2] + Rb2 * sl * tb]
    bleed = np.vstack([seg1, seg2[1:]])
    B_end = bleed[-1]

    # ---------------- muffler chamber in the core above the bleed
    top = 0.0
    ch_r = P["ch_d"] / 2
    z_min = min(main[:, 2].min() - extents(rad.max())[0] - P["wall"], E[2] - br - P["wall"])
    # chamber must not intrude into the helix: check radial clearance per height
    clr_ch = float(np.min(R - extents(rad[sac > 0])[0] - ch_r))
    # helix clearance of the bleed coil
    clr_bleed = float(R - extents(r_end)[0] - (Rb2 + br))

    outer_r = R + extents(rad.max())[0] + P["wall"]
    H = top - z_min

    body = trimesh.creation.cylinder(radius=outer_r, height=H, sections=180)
    body.apply_translation([0, 0, (top + z_min) / 2])
    ch_main = sweep(main, rad, P["seg"])
    ext = sweep(np.array([[R, yb, top + 5.0], [R, yb, -1.0]]),
                np.array([P["rec_top_d"] / 2] * 2), P["seg"], teardrop=False)
    ch_b = sweep(bleed, np.full(len(bleed), br), 24)
    ch_bt = sweep(np.array([B_end, B_end + [0, 0, 2.0]]), np.array([br, br]), 24, teardrop=False)
    cav = trimesh.creation.cylinder(radius=ch_r, height=top - zfloor + 2, sections=128)
    cav.apply_translation([0, 0, (top + zfloor) / 2 + 1])
    # 45-deg cone floor is not needed (bleed hole in a flat floor printed on infill)
    cutters = trimesh.boolean.union([ch_main, ext, ch_b, ch_bt, cav], engine="manifold")
    solid = trimesh.boolean.difference([body, cutters], engine="manifold")

    # air domain for 3D: bore (from shank tip) + bleed + chamber up to lid underside
    tip = sac >= -P["entry_cone"]                 # from the shank tip
    air_main = sweep(main[tip], rad[tip], P["seg"])
    air_ch = trimesh.creation.cylinder(radius=ch_r, height=P["ch_L"], sections=128)
    air_ch.apply_translation([0, 0, zfloor + P["ch_L"] / 2])
    air = trimesh.boolean.union([air_main, ch_b, ch_bt, air_ch], engine="manifold")

    # lid
    c = P["fit_clear"]
    plug = trimesh.creation.cylinder(radius=ch_r - c, height=P["lid_plug"], sections=128)
    plug.apply_translation([0, 0, P["lid_plug"] / 2])
    flange_r = min(np.hypot(R, yb) - P["rec_top_d"] / 2 - 1.5, ch_r + 4)
    flange = trimesh.creation.cylinder(radius=flange_r, height=2.5, sections=128)
    flange.apply_translation([0, 0, P["lid_plug"] + 1.25])
    lid = trimesh.boolean.union([plug, flange], engine="manifold")
    pocket = trimesh.creation.cylinder(radius=10.0, height=P["lid_plug"] - 2.0 + 0.01, sections=64)
    pocket.apply_translation([0, 0, (P["lid_plug"] - 2.0) / 2 - 0.005])
    holes = []
    hole_xy = [(0.0, 0.0)] + [(5.0 * np.cos(2 * np.pi * k / 6), 5.0 * np.sin(2 * np.pi * k / 6))
                              for k in range(P["n_hole"] - 1)]
    for x, y in hole_xy:
        h = trimesh.creation.cylinder(radius=P["hole_d"] / 2, height=30, sections=24)
        h.apply_translation([x, y, 0]); holes.append(h)
    lid = trimesh.boolean.difference([lid, pocket] + holes, engine="manifold")
    lid.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    lid.apply_translation([0, 0, -lid.bounds[0][2]])

    # shift so the body sits on z = 0
    for m in (solid, air):
        m.apply_translation([0, 0, -z_min])
    shift = np.array([0, 0, -z_min])

    # bore length check along the swept centre line
    seglen = np.linalg.norm(np.diff(main[tip], axis=0), axis=1).sum()
    blen = np.linalg.norm(np.diff(bleed, axis=0), axis=1).sum()
    turns = (th[-1]) / (2 * np.pi)
    # min gap between turns (centre-line based, conservative)
    gaps = []
    for i in range(nturn, len(z)):
        lo, _ = extents(r_model(S[i - nturn])); _, up = extents(r_model(S[i]))
        gaps.append(z[i - nturn] - z[i] - lo - up)
    info = dict(
        body_diameter_mm=round(2 * outer_r, 1), body_height_mm=round(H, 1),
        helix_turns=round(turns, 2),
        bore_centerline_length_mm=round(seglen, 1), bore_model_length_mm=round(L_bore, 1),
        bore_diameter_mm=[round(2 * min(X[:NCTRL]), 2), round(2 * max(X[:NCTRL]), 2)],
        min_bend_ratio_R_over_r=round(R / rad.max(), 2),
        min_turn_gap_mm=round(min(gaps), 2) if gaps else None,
        chamber_to_helix_wall_mm=round(clr_ch, 1), bleed_to_helix_wall_mm=round(clr_bleed, 1),
        bleed_d_mm=round(bd, 2), bleed_length_model_mm=round(bL, 1), bleed_length_cad_mm=round(blen, 1),
        chamber_volume_cc=round(np.pi * ch_r**2 * P["ch_L"] / 1000, 1),
        body_watertight=bool(solid.is_watertight), lid_watertight=bool(lid.is_watertight),
        air_watertight=bool(air.is_watertight),
        air_volume_cc=round(air.volume / 1000, 1),
        body_material_cc=round(solid.volume / 1000, 1),
        shank_tip_xyz_mm=(main[tip][0] + shift).round(2).tolist(),
        closed_end_xyz_mm=(E + shift).round(2).tolist(),
        lid_hole_xy_mm=[list(map(lambda v: round(v, 2), h)) for h in hole_xy],
    )
    cl = np.c_[sac[tip], main[tip] + shift, rad[tip]]
    return solid, lid, air, cl, info


if __name__ == "__main__":
    OUT = os.path.join(HERE, "stl_v02")
    os.makedirs(OUT, exist_ok=True)
    body, lid, air, cl, info = build()
    body.export(os.path.join(OUT, "body.stl"))
    lid.export(os.path.join(OUT, "lid.stl"))
    air.export(os.path.join(OUT, "air_domain.stl"))
    np.savetxt(os.path.join(OUT, "centerline.csv"), cl, delimiter=",", fmt="%.3f",
               header="s_mm,x_mm,y_mm,z_mm,r_mm  (s=-10 shank tip, s=0 start of optimised bore)")
    json.dump(dict(params=P, bore_x=X, result=info), open(os.path.join(OUT, "design.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
