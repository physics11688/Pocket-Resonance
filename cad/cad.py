"""
Generate printable STL files for the closed-pipe trumpet resonance trainer.

Body: upright cylinder. A Bb-trumpet mouthpiece goes straight down into a
vertical receiver on the top face; the bore bends into a descending helix,
widens into the "end bulb" at the bottom, and a thin "inertive bleed"
channel climbs up the core into a muffler chamber that is closed by a lid
holding a foam plug.

All internal channels have a 45-degree "teardrop" roof so the body prints
upright without support.

Usage:  python3 cad/cad.py        (writes cad/stl/ files and prints a summary)
"""
import json
import numpy as np
import trimesh

# ------------------------------------------------------------------ params
P = dict(
    bore_d=9.5,          # main bore (equivalent-area diameter), mm
    L_acoustic=1255.0,   # bore length from shank tip to start of end taper, mm
    end_taper=20.0, end_d=15.8, end_L=59.0,   # end bulb
    bleed_d=3.0, bleed_L=100.0,               # inertive bleed
    helix_R=36.0,        # helix centre-line radius
    pitch=14.0,          # helix pitch (vertical distance between turns)
    bulb_slope=0.30,     # descent per unit arc length in taper+bulb
    wall=3.0,            # minimum outer wall
    # receiver for a standard Bb/C trumpet mouthpiece (Morse-like 1:20 taper)
    rec_top_d=10.70, rec_taper=0.05, rec_depth=28.0,
    # muffler chamber in the core, open at the top, closed by lid
    cav_r=21.0, cav_volume_cc=63.0, lid_plug=8.0,
    fit_clear=0.20,      # clearance for the press-fit lid
    seg=48,              # profile resolution
)


def teardrop_profile(r, tip, n):
    """2D profile in (u,v), v = up. tip in [0,1] scales the 45deg roof.
    Radius is scaled so the cross-section area equals that of a circle of r."""
    extra = tip * (1 - np.pi / 4) / np.pi        # roof area / circle area (tip=1)
    r = r / np.sqrt(1 + extra)
    apex = r * (1 + tip * (np.sqrt(2) - 1))
    q = r / np.sqrt(2)
    pts = []
    for i in range(n):
        a = 2 * np.pi * i / n                    # 0 = +u, pi/2 = up
        if tip > 0 and np.pi / 4 <= a <= np.pi / 2:
            t = (a - np.pi / 4) / (np.pi / 4)
            pts.append(((1 - t) * q, (1 - t) * q + t * apex))
        elif tip > 0 and np.pi / 2 < a <= 3 * np.pi / 4:
            t = (a - np.pi / 2) / (np.pi / 4)
            pts.append((-t * q, (1 - t) * apex + t * q))
        else:
            pts.append((r * np.cos(a), r * np.sin(a)))
    return np.array(pts)


def sweep(path, radii, n=48, teardrop=True, cap=True):
    """Sweep a (teardrop) profile along a 3D polyline. Returns trimesh."""
    path = np.asarray(path, float)
    m = len(path)
    T = np.gradient(path, axis=0)
    T /= np.linalg.norm(T, axis=1)[:, None]
    rings = []
    z = np.array([0, 0, 1.0])
    ups = z - T * (T @ z)[:, None]
    hz = np.linalg.norm(ups, axis=1)
    ok = np.where(hz > 1e-3)[0]
    for i in range(m):
        t = T[i]
        if hz[i] > 1e-3:
            V = ups[i] / hz[i]
            tip = min(1.0, hz[i] / np.sin(np.radians(45))) if teardrop else 0.0
        else:
            # vertical tangent: borrow the frame of the nearest tilted point so
            # the profile does not twist where the bore starts to bend
            if len(ok):
                k = ok[np.argmin(abs(ok - i))]
                V = ups[k] / hz[k]
                V = V - t * np.dot(V, t)
                V /= np.linalg.norm(V)
            else:
                V = np.cross(t, [1.0, 0, 0]); V /= np.linalg.norm(V)
            tip = 0.0
        Nv = np.cross(V, t)
        prof = teardrop_profile(radii[i], tip, n)
        ring = path[i] + prof[:, :1] * Nv + prof[:, 1:] * V
        rings.append(ring)
    verts = np.vstack(rings)
    faces = []
    for i in range(m - 1):
        a0, b0 = i * n, (i + 1) * n
        for j in range(n):
            j2 = (j + 1) % n
            faces.append([a0 + j, b0 + j2, b0 + j])
            faces.append([a0 + j, a0 + j2, b0 + j2])
    if cap:
        c0 = len(verts); verts = np.vstack([verts, path[0]])
        c1 = len(verts); verts = np.vstack([verts, path[-1]])
        e = (m - 1) * n
        for j in range(n):
            j2 = (j + 1) % n
            faces.append([c0, j2, j])
            faces.append([c1, e + j, e + j2])
    mesh = trimesh.Trimesh(verts, np.array(faces), process=True)
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def build(P):
    r = P["bore_d"] / 2
    R = P["helix_R"]
    pitch = P["pitch"]
    slope = pitch / (2 * np.pi * R)
    rec_bot_d = P["rec_top_d"] - P["rec_taper"] * P["rec_depth"]

    # ---- path pieces (z measured downward from top face first, fixed later)
    pts, rad, ac = [], [], []    # ac: acoustic length marker
    # receiver (vertical, tapered) – not part of acoustic length
    Rb = 14.0
    phi_end = np.pi / 2 - np.arctan(slope)       # angle turned in the bend
    yb = -Rb * (1 - np.cos(phi_end))             # receiver y so bend ends at y=0
    for s in np.linspace(0, P["rec_depth"], 30):
        pts.append([R, yb, -s]); rad.append((P["rec_top_d"] - P["rec_taper"] * s) / 2)
    # transition from shank tip (~rec_bot_d) to bore: 6 mm cone, then straight 6
    z0 = -P["rec_depth"]
    for s in np.linspace(0, 12, 13)[1:]:
        pts.append([R, yb, z0 - s])
        rad.append(np.interp(s, [0, 6, 12], [rec_bot_d / 2, r, r]))
    used = 12.0
    # bend: from -z to helix tangent (0,1,-slope)  — arc in the y-z plane
    zb = z0 - 12
    for ph in np.linspace(0, phi_end, 40)[1:]:
        pts.append([R, yb + Rb * (1 - np.cos(ph)), zb - Rb * np.sin(ph)]); rad.append(r)
    used += Rb * phi_end
    # helix: param theta from small start angle so it continues the bend end
    z_end = pts[-1][2]
    th0 = 0.0
    L_helix = P["L_acoustic"] - used
    dth = L_helix / (R * np.sqrt(1 + slope**2))
    ths = np.linspace(th0, th0 + dth, int(dth / 0.05))
    for th in ths[1:]:
        pts.append([R * np.cos(th), R * np.sin(th),
                    z_end - R * slope * (th - th0)]); rad.append(r)
    # taper + bulb, steeper descent
    th_a = ths[-1]; z_a = pts[-1][2]
    bs = P["bulb_slope"]
    Lb = P["end_taper"] + P["end_L"]
    dthb = Lb / (R * np.sqrt(1 + bs**2))
    for th in np.linspace(th_a, th_a + dthb, 60)[1:]:
        s = (th - th_a) * R * np.sqrt(1 + bs**2)
        pts.append([R * np.cos(th), R * np.sin(th), z_a - R * bs * (th - th_a)])
        rad.append(np.interp(s, [0, P["end_taper"], Lb],
                             [r, P["end_d"] / 2, P["end_d"] / 2]))
    main = np.array(pts); rad = np.array(rad)
    th_e = th_a + dthb
    E = main[-1]

    # bleed: radially inward (horizontal) then vertical up
    inner_r = 8.0
    radial_len = R - inner_r
    Q = np.array([inner_r * np.cos(th_e), inner_r * np.sin(th_e), E[2]])
    vert_len = P["bleed_L"] - radial_len
    # shift bleed start into the bulb end by a bit (overlap for boolean)
    bleed_h = np.linspace(E, Q, 30)
    bleed_v = np.array([Q + [0, 0, s] for s in np.linspace(0, vert_len, 30)])

    # geometry extents
    z_min = main[:, 2].min() - P["end_d"] / 2 - P["wall"]
    H_top = 0.0
    z_floor = Q[2] + vert_len                     # cavity floor (bleed exit)
    cav_h_needed = P["cav_volume_cc"] * 1000 / (np.pi * P["cav_r"]**2) + P["lid_plug"]
    if z_floor + cav_h_needed > H_top:
        raise SystemExit(f"cavity does not fit: need {z_floor + cav_h_needed:.1f} > 0; "
                         "increase L, pitch, or reduce bleed_L / cavity volume")
    cav_h = H_top - z_floor                       # use all available height
    outer_r = R + P["end_d"] / 2 * 1.0 + P["wall"]

    # ---- solids
    H = H_top - z_min
    body = trimesh.creation.cylinder(radius=outer_r, height=H, sections=160)
    body.apply_translation([0, 0, (H_top + z_min) / 2])
    ch_main = sweep(main, rad, P["seg"])
    # extend receiver above top to cut cleanly
    ext = sweep(np.array([[R, yb, 5.0], [R, yb, -1.0]]),
                np.array([P["rec_top_d"] / 2] * 2), P["seg"], teardrop=False)
    ch_bh = sweep(bleed_h, np.full(len(bleed_h), P["bleed_d"] / 2), 24)
    ch_bv = trimesh.creation.cylinder(radius=P["bleed_d"] / 2, height=vert_len + 1.0,
                                      sections=32)
    ch_bv.apply_translation(Q + [0, 0, vert_len / 2])
    cav = trimesh.creation.cylinder(radius=P["cav_r"], height=cav_h + 2, sections=128)
    cav.apply_translation([0, 0, z_floor + cav_h / 2 + 1])
    # chamfered cavity floor isn't needed (floor is printed on infill, fine)
    cutters = trimesh.boolean.union([ch_main, ext, ch_bh, ch_bv, cav], engine="manifold")
    solid = trimesh.boolean.difference([body, cutters], engine="manifold")
    solid.apply_translation([0, 0, -z_min])      # bottom at z=0

    # ---- lid: plug + small flange, foam pocket, outlet holes
    c = P["fit_clear"]
    plug = trimesh.creation.cylinder(radius=P["cav_r"] - c, height=P["lid_plug"], sections=128)
    plug.apply_translation([0, 0, P["lid_plug"] / 2])
    flange_r = min(np.hypot(R, yb) - P["rec_top_d"] / 2 - 1.5, P["cav_r"] + 4)
    flange = trimesh.creation.cylinder(radius=flange_r, height=2.5, sections=128)
    flange.apply_translation([0, 0, P["lid_plug"] + 1.25])
    lid = trimesh.boolean.union([plug, flange], engine="manifold")
    pocket = trimesh.creation.cylinder(radius=8.0, height=P["lid_plug"] - 2.0 + 0.01, sections=64)
    pocket.apply_translation([0, 0, (P["lid_plug"] - 2.0) / 2 - 0.005])   # opens downward
    holes = [trimesh.creation.cylinder(radius=1.25, height=20, sections=24)]
    for k in range(6):
        a = 2 * np.pi * k / 6
        h = trimesh.creation.cylinder(radius=1.25, height=20, sections=24)
        h.apply_translation([4.5 * np.cos(a), 4.5 * np.sin(a), 0])
        holes.append(h)
    lid = trimesh.boolean.difference([lid, pocket] + holes, engine="manifold")
    # print flange-down: flip
    lid.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    lid.apply_translation([0, 0, -lid.bounds[0][2]])

    # ---- receiver fit test piece (top 40 mm of the receiver, vertical)
    tst_h = P["rec_depth"] + 4
    tst = trimesh.creation.cylinder(radius=P["rec_top_d"] / 2 + 3, height=tst_h, sections=96)
    tst.apply_translation([0, 0, -tst_h / 2])
    rc = sweep(np.array([[0, 0, 1.0], [0, 0, -P["rec_depth"]]]),
               np.array([P["rec_top_d"] / 2 + P["rec_taper"] / 2,
                         rec_bot_d / 2]), 64, teardrop=False)
    bore = trimesh.creation.cylinder(radius=r * 0.95, height=20, sections=48)
    bore.apply_translation([0, 0, -P["rec_depth"] - 5])
    test = trimesh.boolean.difference([tst, rc, bore], engine="manifold")
    test.apply_translation([0, 0, tst_h])

    info = dict(
        body_diameter_mm=round(2 * outer_r, 1), body_height_mm=round(H, 1),
        helix_turns=round(dth / (2 * np.pi), 2),
        acoustic_main_length_mm=P["L_acoustic"],
        bleed_length_mm=P["bleed_L"],
        cavity_volume_cc=round(np.pi * P["cav_r"]**2 * (cav_h - P["lid_plug"]) / 1000, 1),
        cavity_height_mm=round(cav_h, 1),
        body_watertight=bool(solid.is_watertight),
        lid_watertight=bool(lid.is_watertight),
        body_volume_cc=round(solid.volume / 1000, 1),
    )
    return solid, lid, test, info


if __name__ == "__main__":
    import os
    OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stl")
    os.makedirs(OUT, exist_ok=True)
    body, lid, test, info = build(P)
    body.export(os.path.join(OUT, "body.stl"))
    lid.export(os.path.join(OUT, "lid.stl"))
    test.export(os.path.join(OUT, "receiver_test.stl"))
    json.dump(dict(params=P, result=info), open(os.path.join(OUT, "design.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))
