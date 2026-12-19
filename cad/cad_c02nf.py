"""
C02-NF: foam-free C02 (owner 2026-12-20: no sponge; playing feel first).

Built on the repaired C02-F1 body (cad/cad_v02.py -> cad/cad_v02_portfix.py,
ChatGPT's repair, unchanged).  Only the muffler outlet changes:
  * the lid has NO holes and no foam pocket (plain plug + flange);
  * a straight vertical outlet tube, inner diameter 8 mm, runs on the body axis
    from 6 mm below the lid underside, down through a standpipe inside the
    chamber and through the solid core, and opens in the centre of the bottom
    face.  Acoustic model (sim/muffler_nofoam.py): outlet 8 x 151 mm, chamber
    ~92 cc, Helmholtz ~103 Hz, peaks unchanged, mean-flow loss ~190 Pa at
    0.2 L/s (computed, not measured).
  * When played, the body is held with its axis horizontal: the bottom face
    (outlet) points forward, away from the player, and condensate drains out.
Straight vertical tube -> prints upright without support.

Gate (fails loudly): every air passage is checked by cross-section area
(bleed->chamber opening, outlet tube along its length, standpipe-to-lid gap),
not only watertightness (the original C02 port bug passed that check).

Usage: python3 cad/cad_v02.py && python3 cad/cad_v02_portfix.py && python3 cad/cad_c02nf.py
Outputs cad/stl_c02nf/: body.stl, lid.stl, air_domain.stl, design.json
"""
import os, json
import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "stl_v02_portfix")
OUT = os.path.join(HERE, "stl_c02nf")
P = dict(out_d=8.0, pipe_wall=2.0, gap_below_lid=6.0, ch_r=21.0, ch_L=72.0, lid_plug=8.0,
         fit_clear=0.20, flange_h=2.5)


def section_areas(mesh, z, rmax=None, amax=None):
    s = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    if s is None:
        return []
    pl, T = s.to_2D()
    out = []
    for p in pl.polygons_full:
        c = T @ np.r_[p.centroid.x, p.centroid.y, 0, 1]
        if (rmax is None or np.hypot(c[0], c[1]) < rmax) and (amax is None or p.area < amax):
            out.append((round(float(np.hypot(c[0], c[1])), 2), round(float(p.area), 2)))
    return out


def main():
    body = trimesh.load_mesh(os.path.join(SRC, "body.stl"))
    air = trimesh.load_mesh(os.path.join(SRC, "air_domain.stl"))
    top = body.bounds[1][2]
    lid_under = top - P["lid_plug"]
    floor = lid_under - P["ch_L"]
    z_pipe_top = lid_under - P["gap_below_lid"]
    ro = P["out_d"] / 2
    rw = ro + P["pipe_wall"]

    stand = trimesh.creation.cylinder(radius=rw, height=z_pipe_top - floor + 1.0, sections=96)
    stand.apply_translation([0, 0, (z_pipe_top + floor - 1.0) / 2])
    bore = trimesh.creation.cylinder(radius=ro, height=z_pipe_top + 2.0, sections=96)
    bore.apply_translation([0, 0, (z_pipe_top - 2.0) / 2])
    new_body = trimesh.boolean.difference([trimesh.boolean.union([body, stand], engine="manifold"), bore],
                                          engine="manifold")
    stand_air = trimesh.creation.cylinder(radius=rw, height=z_pipe_top - floor, sections=96)
    stand_air.apply_translation([0, 0, (z_pipe_top + floor) / 2])
    bore_air = trimesh.creation.cylinder(radius=ro, height=z_pipe_top, sections=96)
    bore_air.apply_translation([0, 0, z_pipe_top / 2])
    new_air = trimesh.boolean.union([trimesh.boolean.difference([air, stand_air], engine="manifold"), bore_air],
                                    engine="manifold")

    # lid: plain plug + flange, no holes (flange radius as the v0.2 lid)
    c = P["fit_clear"]
    plug = trimesh.creation.cylinder(radius=P["ch_r"] - c, height=P["lid_plug"], sections=128)
    plug.apply_translation([0, 0, P["lid_plug"] / 2])
    old_lid = trimesh.load_mesh(os.path.join(SRC, "lid.stl"))
    flange_r = (old_lid.bounds[1][0] - old_lid.bounds[0][0]) / 2
    flange = trimesh.creation.cylinder(radius=flange_r, height=P["flange_h"], sections=128)
    flange.apply_translation([0, 0, P["lid_plug"] + P["flange_h"] / 2])
    lid = trimesh.boolean.union([plug, flange], engine="manifold")
    lid.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    lid.apply_translation([0, 0, -lid.bounds[0][2]])

    # ---------------- gates
    nominal_out = np.pi * ro ** 2
    nominal_bleed = np.pi * (4.9127 / 2) ** 2
    checks = {}
    checks["body_watertight_single"] = bool(new_body.is_watertight and len(new_body.split(only_watertight=False)) == 1)
    checks["air_watertight_single"] = bool(new_air.is_watertight and len(new_air.split(only_watertight=False)) == 1)
    checks["lid_watertight"] = bool(lid.is_watertight)
    bleed_open = [a for r, a in section_areas(new_air, floor - 0.02, amax=100) if 8 < r < 14]
    checks["bleed_opening_mm2"] = bleed_open
    tube = {}
    for z in (0.5, 10, 40, floor - 1, floor + 10, z_pipe_top - 1):
        tube[round(float(z), 1)] = [a for r, a in section_areas(new_air, z, rmax=1.0, amax=200)]
    checks["outlet_tube_area_mm2_by_z"] = tube
    gap_area = 2 * np.pi * ro * P["gap_below_lid"]
    ann = np.pi * (P["ch_r"] ** 2 - rw ** 2)
    ch_sec = [a for r, a in section_areas(new_air, floor + 30, rmax=1.0) if a > 200]
    checks["chamber_annulus_mm2"] = ch_sec
    ok = (checks["body_watertight_single"] and checks["air_watertight_single"] and checks["lid_watertight"]
          and len(bleed_open) == 1 and bleed_open[0] > 0.95 * nominal_bleed
          and all(len(v) == 1 and abs(v[0] - nominal_out) < 0.03 * nominal_out for v in tube.values())
          and gap_area > 2 * nominal_out
          and len(ch_sec) == 1 and abs(ch_sec[0] - ann) < 0.02 * ann)
    info = dict(status="CAD only; not printed, not measured; playing feel unverified",
                base="C02-F1 (cad_v02.py + cad_v02_portfix.py)", params=P,
                body_diameter_mm=round(float(body.bounds[1][0] - body.bounds[0][0]), 1),
                body_height_mm=round(float(top - body.bounds[0][2]), 1),
                outlet_tube_length_mm=round(float(z_pipe_top), 1),
                outlet_bottom_xy_mm=[0.0, 0.0],
                chamber_floor_z_mm=round(float(floor), 2), standpipe_top_z_mm=round(float(z_pipe_top), 2),
                chamber_air_cc=round(float(np.pi * P["ch_r"] ** 2 * P["ch_L"] - np.pi * rw ** 2 * (z_pipe_top - floor)) / 1000, 1),
                standpipe_lid_gap_area_mm2=round(float(gap_area), 1),
                air_volume_cc=round(float(new_air.volume / 1000), 1),
                body_material_cc=round(float(new_body.volume / 1000), 1),
                checks=checks, all_gates_passed=bool(ok))
    if not ok:
        print(json.dumps(info, indent=1)); raise SystemExit("C02-NF CAD gate FAILED")
    os.makedirs(OUT, exist_ok=True)
    new_body.export(os.path.join(OUT, "body.stl")); lid.export(os.path.join(OUT, "lid.stl"))
    new_air.export(os.path.join(OUT, "air_domain.stl"))
    json.dump(info, open(os.path.join(OUT, "design.json"), "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
