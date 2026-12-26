"""STEP of the one-piece body (computed geometry).  True surfaces: outer cylinder, folded bore, tubes, branch, receiver, drains.
The two chambers are faceted (planes), because their outline follows the bore walls.  Needs: pip install cadquery-ocp
Usage: cd cad; python3 export_step.py tv2_s3.json ../sim/results/layout_tv2_s3.json tv2_s3/pocket_resonance_one_piece.step"""
import sys, os, json, time
import numpy as np, cad_tv2 as C, tv2
from OCP.gp import gp_Pnt, gp_Dir, gp_Ax2, gp_Circ
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeCone, BRepPrimAPI_MakeHalfSpace
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeWire, BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Sewing, BRepBuilderAPI_MakeSolid
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepLib import BRepLib
from OCP.GProp import GProp_GProps
from OCP.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCP.STEPControl import STEPControl_Writer, STEPControl_AsIs
from OCP.Interface import Interface_Static
from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE, TopAbs_SHELL
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from OCP.TopTools import TopTools_ListOfShape
H, W, REC, RO = C.H, C.W, C.REC, C.RO
pt = lambda v: gp_Pnt(*map(float, v)); dr = lambda v: gp_Dir(*map(float, v))


def vol(s): g = GProp_GProps(); BRepGProp.VolumeProperties_s(s, g); return g.Mass()


def count(s, k):
    e, n = TopExp_Explorer(s, k), 0
    while e.More(): n += 1; e.Next()
    return n


def cone(a, d, l, r0, r1):
    ax = gp_Ax2(pt(a), dr(d)); return BRepPrimAPI_MakeCylinder(ax, float(r0), float(l)).Shape() if abs(r0 - r1) < 1e-6 else BRepPrimAPI_MakeCone(ax, float(r0), float(r1), float(l)).Shape()


def boolean(op, a, tools):
    A, B = TopTools_ListOfShape(), TopTools_ListOfShape(); A.Append(a); [B.Append(t) for t in tools]; o = op(); o.SetArguments(A); o.SetTools(B); o.SetRunParallel(True); o.SetFuzzyValue(1e-5); o.Build(); assert o.IsDone(), "boolean failed"; return o.Shape()


def faceted(M, tol=float(os.environ.get("TOL", ".03"))):
    """manifold solid -> OCC solid of planar faces, coplanar triangles merged"""
    q = M.simplify(tol).to_mesh(); V = np.asarray(q.vert_properties)[:, :3].astype(float); s = BRepBuilderAPI_Sewing(1e-5)
    for f in np.asarray(q.tri_verts):
        w = BRepBuilderAPI_MakePolygon(pt(V[f[0]]), pt(V[f[1]]), pt(V[f[2]]), True)
        if w.IsDone():
            g = BRepBuilderAPI_MakeFace(w.Wire(), True)
            if g.IsDone(): s.Add(g.Face())
    s.Perform(); e = TopExp_Explorer(s.SewedShape(), TopAbs_SHELL); sol = BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(e.Current())).Solid(); BRepLib.OrientClosedSolid_s(sol)
    u = ShapeUpgrade_UnifySameDomain(sol, True, True, False); u.SetLinearTolerance(1e-4); u.SetAngularTolerance(1e-3); u.Build(); return u.Shape()


def bore(p, lay):
    """straight runs and U-bends as smooth lofts through circles; radius from the design's profile along the arc length"""
    n = int(p["runs"]); P, zb, ze, _ = C.Q.unpack(np.array(lay["z"]), n); P = np.array(P); a = tv2.radii(p); xs = np.linspace(0, p["L_mm"], len(a)); rad = lambda s: float(np.interp(s, xs, a)); s = 0.; z = H - REC; out = []
    def loft(X, T, S):
        o = BRepOffsetAPI_ThruSections(True, len(S) == 2, 1e-5)
        for x, t, q in zip(X, T, S): o.AddWire(BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(gp_Ax2(pt(x), dr(t), dr(N)), rad(q))).Edge()).Wire())
        o.CheckCompatibility(False); o.Build(); assert o.IsDone(); out.append(o.Shape())
    for i in range(n):
        z1 = zb[i] if i < n - 1 else ze; j = min(i, n - 2); e = P[j + 1] - P[j]; N = np.r_[-e[1], e[0], 0] / np.hypot(*e); d = np.sign(z1 - z); l = abs(z1 - z); k = np.r_[s, xs[(xs > s + .3) & (xs < s + l - .6)], s + l - (.3 if i == n - 1 else 0)]      # the last run stops 0.3 mm below the chamber floor (coincident faces split the solid)
       
        for u, v in zip(k[:-1], k[1:]): loft([np.r_[P[i], z + d * (q - s)] for q in (u, v)], [(0, 0, d)] * 2, (u, v))      # exact cones between the profile nodes
        s += l; z = z1
        if i < n - 1:
            R = np.hypot(*e) / 2; m = (P[i] + P[i + 1]) / 2; h = e / np.hypot(*e); th = np.linspace(0, np.pi, 17)
            loft([np.r_[m - R * np.cos(t) * h, z + d * R * np.sin(t)] for t in th], [np.r_[np.sin(t) * h, d * np.cos(t)] for t in th], s + R * th); s += np.pi * R
    print("bore length", round(s, 2), "design", round(p["L_mm"], 2)); return out, P


if __name__ == "__main__":
    f = sys.argv[1]; p = json.load(open(f if os.path.exists(f) else os.path.join(C.ROOT, "sim/results", f)))["tv"]; lay = json.load(open(sys.argv[2])); t0 = time.time(); keep = {}; d0 = float(lay.get("rec_d0", C.REC_D0))
    body, air, rep = C.build(p, lay); C.build(p, lay, keep=keep); T, P = bore(p, lay); up = (0, 0, 1); x0 = P[0]; e3 = keep["bore_end"]; zp = keep["zp"]; a = tv2.radii(p)
    T += [cone((*x0, H - REC - .01), up, REC + 1., (d0 - C.REC_TAPER * REC) / 2, d0 / 2 + C.REC_TAPER * .995 / 2), cone((e3[0], e3[1], e3[2] - 1.), up, 1.5, a[-1] - .02, a[-1] - .02)]
    nb = len(T) - 1; T += [faceted(keep[k]) for k in ("c0", "c1")]; print("chambers", [(count(q, TopAbs_FACE), round(vol(q) / 1e3, 2)) for q in T[-2:]], "design", [round(keep[k].volume() / 1e3, 2) for k in ("c0", "c1")], round(time.time() - t0), "s", flush=True)
    path = np.array(C.Q.path(np.array(lay["z"]), int(p["runs"]), np.linspace(0, 1 - 1e-12, 420))[0]); near = C.grow(path, np.interp(np.linspace(0, 1, 420), np.linspace(0, 1, len(a)), a) + 1.1); tub = [(x, y, z0, z1, q) for (x, y), (z0, z1, q) in zip(lay["tubes_xy"], lay["tubes_ext"])]
    for k, (x, y, z0, z1, q) in enumerate(tub):
        if k == 2: T.append(cone((x, y, z0), up, z1 - z0, q, q)); continue
        lo = z0 - (q + W + .5 if k == 1 else 1.); t = cone((x, y, lo), up, z1 + .5 - lo, q, q)      # ends well inside the chamber: nearly coincident faces leave a membrane
       
        if k == 1:      # lower end cut at 45 degrees, as mitre()
            e = np.array([x, y]) / np.hypot(x, y); nn = np.r_[e, 1.] / np.sqrt(2); from_ = np.array([x, y, z0]) - .01 * nn; from OCP.gp import gp_Pln
            t = boolean(BRepAlgoAPI_Cut, t, [BRepPrimAPI_MakeHalfSpace(BRepBuilderAPI_MakeFace(gp_Pln(pt(from_), dr(nn))).Face(), pt(from_ - 50 * nn)).Solid()])
        T.append(t); o = tub[1 - k]; box = C.MF.cube((2 * q + 6, 2 * q + 6, 4.), True).translate((x, y, z1)); g = [faceted(c, .01) for c in (near ^ box).decompose() if c.volume() > .01]
        fl = cone((x, y, z1 - 1.2), up, 1.5, q, q + 1.25); T.append(boolean(BRepAlgoAPI_Cut, fl, g + [cone((o[0], o[1], o[2] - 1), up, o[3] - o[2] + 1.5, o[4] + 1.1, o[4] + 1.1)]))
    (b, l, d), = tv2.branches(p); b = C.Q.path(np.array(lay["z"]), int(p["runs"]), np.array([b]))[0][0]; bx, by = lay["tubes_xy"][2]; zc = b[2] + (d / 2 if tub[2][3] > b[2] + 1 else -d / 2); v = np.array([bx - b[0], by - b[1], 0]); T.append(cone((b[0], b[1], zc), v, np.linalg.norm(v), d / 2, d / 2))
    for q in rep.get("drains", []):
        A, u = np.radians(q["az"]), np.radians(q["up"]); w = np.array([np.cos(A), np.sin(A), 0]); ax = np.array([np.cos(A) * np.cos(u), np.sin(A) * np.cos(u), np.sin(u)]); o = np.array([q["x"], q["y"], q["z"]]); l = q["skin"] - q["tip"]
        T.append(cone(o + w * q["tip"], ax, l + 1., C.DR, C.DR + (C.DR2 - C.DR) * (l + 1) / l)); s0 = 0. if q["name"] == "bore" else q["tip"] - 1.; T.append(cone(o + w * s0, w, q["tip"] + .5 - s0, C.DR - .02, C.DR - .02))
    print(len(T), "tools", round(time.time() - t0), "s", flush=True); S = BRepPrimAPI_MakeCylinder(RO, H).Shape()
    for q in T[:nb] + T[nb + 1:nb + 3] + [T[nb]] + T[nb + 3:]: t1 = time.time(); S = boolean(BRepAlgoAPI_Cut, S, [q]); print(count(q, TopAbs_FACE), "->", count(S, TopAbs_FACE), "solids", count(S, TopAbs_SOLID), round(vol(S) / 1e3, 2), "cc", round(time.time() - t1, 1), "s", flush=True)      # one at a time (a single cut with all tools does not finish); chambers before the tubes that open into them, else the tube caps stay as sheets
    print("cut", round(time.time() - t0), "s: solids", count(S, TopAbs_SOLID), "faces", count(S, TopAbs_FACE), "valid", BRepCheck_Analyzer(S).IsValid(), "volume cc", round(vol(S) / 1e3, 2), "STL solid", round(body.volume() / 1e3, 2), flush=True)
    e = TopExp_Explorer(S, TopAbs_SOLID); sol = []
    while e.More(): sol.append(e.Current()); e.Next()
    print([round(vol(q), 3) for q in sol]); sol = max(sol, key=vol); Interface_Static.SetCVal_s("write.step.unit", "MM"); w = STEPControl_Writer(); Interface_Static.SetIVal_s("write.surfacecurve.mode", 0); w.Transfer(sol, STEPControl_AsIs); w.Write(sys.argv[3]); print("written", round(os.path.getsize(sys.argv[3]) / 1e6, 1), "MB", round(time.time() - t0), "s")
