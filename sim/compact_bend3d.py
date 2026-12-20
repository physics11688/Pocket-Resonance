"""How much does a tighter coil of the main bore shift the resonances?
(3D FEM vs 1D, computed; for the compact packaging study pack_compact.py)

Only the main bore (C12 profile, 1406 mm) is modelled: rigid wall at the
mouthpiece end, p = 0 at the far end (the bleed/chambers are a low
impedance there).  It is wound as a helix of radius RH (64 = C11 3D model,
48, 38.7 = layout D) with pitch 25 mm (turns share walls).  Each 3D mode is
compared with the lossless 1D plane-wave model of the same stations, so the
result is the cents shift caused by the bend alone.  The full C11 3D model
gave +2.5 cents at RH 64; the compact shift is that plus the difference
between RH and 64 here.  Reuses the mesher/solver of c11_fem3d.py.
Usage: OPENBLAS_NUM_THREADS=4 python3 sim/compact_bend3d.py [design.json] [factor]
  -> results/compact_bend3d.json"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c11_fem3d as F

PITCH = 25.0


def build_main(design, RH):
    m = np.array(design["main"]); Lm = m[-1] * 1000; rm = m[:-1]
    turns = Lm / np.hypot(2 * np.pi * RH, PITCH); H = turns * PITCH
    helix = lambda u: np.c_[RH * np.cos(2 * np.pi * turns * u), RH * np.sin(2 * np.pi * turns * u), H * (1 - u)]
    P, r = F.stations(helix, np.linspace(0, Lm, len(rm)), rm, 4.0)
    return [dict(name="main", P=P, r=r)], dict(RH=RH, turns=float(turns), height=float(H))


def geometry(paths):
    import gmsh
    occ = gmsh.model.occ
    for p in paths:
        T, X = F.frames(p["P"]); loops = []
        for q, r, tt, xx in zip(p["P"], p["r"], T, X):
            c = occ.addCircle(*q, r, zAxis=list(tt), xAxis=list(xx)); loops.append(occ.addCurveLoop([c]))
        occ.addThruSections(loops, makeSolid=True, makeRuled=False)
    occ.synchronize()


if __name__ == "__main__":
    import gmsh
    fn = next((a for a in sys.argv[1:] if a.endswith(".json")), "c12_warp.json")
    fac = float(next((a for a in sys.argv[1:] if not a.endswith(".json")), 0.8))
    d = json.load(open(fn if os.path.isabs(fn) else os.path.join(HERE, "results", fn)))
    out = dict(status="computed: lossless P2 FEM vs lossless 1D, main bore only, rigid start, p=0 end",
               design=os.path.basename(fn), mesh_factor=fac, pitch_mm=PITCH, runs={})
    for RH in (64.0, 48.0, 38.7):
        paths, info = build_main(d, RH); F._REG.update(paths=paths, cham=[])
        print("RH", RH, "bend ratio min", round(F.bend_ratio(paths[0]), 2), "clearance", F.clearance(paths, [])[0], flush=True)
        f1 = F.eig1d(paths, []); f1 = f1[f1 > 60]
        t0 = time.time(); gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.option.setNumber("General.NumThreads", 4); gmsh.option.setNumber("Mesh.MaxNumThreads3D", 4)
        geometry(paths); mt = F.mesh(paths, fac); gmsh.finalize()
        p = paths[0]; e = p["P"][-1]; et = p["P"][-1] - p["P"][-2]; et /= np.linalg.norm(et)
        f3, ndof, nf, _ = F.eig3d(mt, e, et, p["r"][-1])
        f3 = f3[f3 > 60]
        pairs = []
        for a in f1:
            b = f3[np.argmin(np.abs(f3 - a))]
            pairs.append(dict(f1d=float(a), f3d=float(b), cents=float(1200 * np.log2(b / a))))
        print(f"  tets {mt.t.shape[1]} {time.time()-t0:.0f}s", " ".join(f"{q['f1d']:.0f}:{q['cents']:+.1f}" for q in pairs), flush=True)
        out["runs"][str(RH)] = dict(info, tets=int(mt.t.shape[1]), modes=pairs)
        json.dump(out, open(os.path.join(HERE, "results", "compact_bend3d.json"), "w"), indent=1)
