"""Plan T bundle layout (pack_tv.py --bundle): how much do the tight U-bends of a
Trova-like straight-run bundle shift the main-bore resonances?  (3D FEM vs 1D, computed)

Only the main bore of a tv.py design is modelled (rigid wall at the mouthpiece end,
p = 0 at the far end, as in compact_bend3d.py).  It is laid out as N straight runs in
one plane joined by half-circle U-bends of centre radius RB.  Each 3D mode is compared
with the lossless 1D plane-wave model of the same stations: the cents shift is the bend
effect alone.  Reuses the mesher/solver of c11_fem3d.py.
Usage: OPENBLAS_NUM_THREADS=4 python3 sim/bundle_bend3d.py tv_q5_es.json [factor] [N:RB ...]
  -> results/bundle_bend3d_<design>.json"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c11_fem3d as F
import tv


def serpentine(L, n, RB, m=40000):
    h = (L - (n - 1) * np.pi * RB) / n
    assert h > 0, "runs too short"
    pts = [np.array([0.0, 0.0, 0.0])]
    for k in range(n):
        x = 2 * RB * k; d = -1 if k % 2 == 0 else 1          # down, up, down ...
        z0 = 0.0 if k % 2 == 0 else -h
        s = np.linspace(0, 1, 200)[1:]
        pts += list(np.c_[np.full_like(s, x), np.zeros_like(s), z0 + d * h * s])
        if k < n - 1:
            zc = -h if k % 2 == 0 else 0.0; th = np.linspace(0, np.pi, 120)[1:]
            sg = -1 if k % 2 == 0 else 1                        # bend below (after a down run) or above
            pts += list(np.c_[x + RB - RB * np.cos(th), np.zeros_like(th), zc + sg * RB * np.sin(th)])
    P = np.array(pts); sc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return lambda u: np.c_[[np.interp(np.asarray(u) * sc[-1], sc, P[:, j]) for j in range(3)]].T, h


def build(p, n, RB, ds=3.0):
    L = p["L_mm"]; s_prof = np.linspace(0, L, tv.NA); r_prof = np.array([p[f"a{i}"] for i in range(tv.NA)])
    fun, h = serpentine(L, n, RB)
    P, r = F.stations(fun, s_prof, r_prof, ds)
    return [dict(name="main", P=P, r=r)], dict(runs=n, RB=RB, run_mm=float(h))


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
    fn = sys.argv[1]; fac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
    cases = [tuple(float(x) for x in a.split(":")) for a in sys.argv[3:]] or [(5, 10.0), (5, 15.0), (9, 10.0)]
    p = json.load(open(os.path.join(HERE, "results", fn)))["tv"]
    out = dict(status="computed: lossless P2 FEM vs lossless 1D, main bore only, rigid start, p=0 end; planar serpentine",
               design=fn, mesh_factor=fac, runs={})
    on = os.path.join(HERE, "results", "bundle_bend3d_" + fn.replace(".json", "") + ".json")
    for n, RB in cases:
        n = int(n); paths, info = build(p, n, RB); F._REG.update(paths=paths, cham=[])
        print("N", n, "RB", RB, "run", round(info["run_mm"]), "bend R/r min", round(F.bend_ratio(paths[0]), 2), flush=True)
        f1 = F.eig1d(paths, []); f1 = f1[f1 > 60]
        t0 = time.time(); gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.option.setNumber("General.NumThreads", 4); gmsh.option.setNumber("Mesh.MaxNumThreads3D", 4)
        geometry(paths); mt = F.mesh(paths, fac); gmsh.finalize()
        q = paths[0]; e = q["P"][-1]; et = q["P"][-1] - q["P"][-2]; et /= np.linalg.norm(et)
        f3, ndof, nf, _ = F.eig3d(mt, e, et, q["r"][-1]); f3 = f3[f3 > 60]
        pairs = [dict(f1d=float(a), f3d=float(f3[np.argmin(np.abs(f3 - a))]),
                      cents=float(1200 * np.log2(f3[np.argmin(np.abs(f3 - a))] / a))) for a in f1]
        print(f"  tets {mt.t.shape[1]} {time.time()-t0:.0f}s", " ".join(f"{d['f1d']:.0f}:{d['cents']:+.1f}" for d in pairs), flush=True)
        out["runs"][f"{n}:{RB}"] = dict(info, tets=int(mt.t.shape[1]), modes=pairs)
        json.dump(out, open(on, "w"), indent=1)
