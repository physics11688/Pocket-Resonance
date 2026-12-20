"""Layout D (pack_compact.py): the main-bore coil runs through the chambers.
Does a chamber with the coil inside still act as a plain volume?
Lowest internal (rigid-wall) modes of chamber 1 of layout D, 3D P2 FEM,
vs the empty cylinder of the same radius and height (computed).
Chamber: radius 50.85, height 76 (pack_compact D); obstacle: the last 2.1
turns of the C12 bore (r -> 10) + 1.6 mm wall, helix radius 38.7, pitch
24 mm (the widest bore needs >= 23.2).  Usage: python3 sim/compact_chamber3d.py
  -> results/compact_chamber3d.json"""
import os, sys, json, time
import numpy as np
from scipy.sparse.linalg import eigsh
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import c11_fem3d as F
C = 343.2
RIN, H, RH, W = 50.85, 76.0, 38.7, 1.6


def coil(design, turns=2.1, z0=None, z1=None):
    m = np.array(design["main"]); Lm = m[-1] * 1000; rm = m[:-1]
    seg = 2 * np.pi * RH * turns; s0 = Lm - seg
    rad = lambda s: np.interp(s / Lm, np.linspace(0, 1, len(rm)), rm) + W
    z0 = rad(s0) + 1 if z0 is None else z0; z1 = H - rad(Lm) - 1 if z1 is None else z1
    u = np.linspace(0, 1, 400)
    P = np.c_[RH * np.cos(2 * np.pi * turns * u), RH * np.sin(2 * np.pi * turns * u), z1 + (z0 - z1) * u]
    return P, rad(s0 + seg * u)


def solve(with_coil, fac=1.0, design=None):
    import gmsh
    from skfem import MeshTet, Basis, ElementTetP2, BilinearForm, asm
    from skfem.helpers import dot, grad
    gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 1)
    occ = gmsh.model.occ
    cyl = occ.addCylinder(0, 0, 0, 0, 0, H, RIN)
    if with_coil:
        P, r = coil(design); T, X = F.frames(P); loops = []
        for q, rr, tt, xx in zip(P[::4], r[::4], T[::4], X[::4]):
            c = occ.addCircle(*q, rr, zAxis=list(tt), xAxis=list(xx)); loops.append(occ.addCurveLoop([c]))
        tube = occ.addThruSections(loops, makeSolid=True, makeRuled=False)
        occ.cut([(3, cyl)], tube)
    occ.synchronize()
    vol = sum(occ.getMass(3, v[1]) for v in gmsh.model.getEntities(3)) / 1e3
    gmsh.option.setNumber("Mesh.MeshSizeMax", 4.0 * fac); gmsh.option.setNumber("Mesh.MeshSizeMin", 1.0 * fac)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
    _, _, en = gmsh.model.mesh.getElements(3); tet = en[0].reshape(-1, 4)
    pos = np.zeros(int(tags.max()) + 1, int); pos[tags] = np.arange(len(tags)); t = pos[tet]
    used = np.unique(t); remap = -np.ones(len(xyz), int); remap[used] = np.arange(len(used))
    mt = MeshTet(xyz[used].T.copy(), remap[t].T.copy()); gmsh.finalize()
    b = Basis(mt, ElementTetP2())
    K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), b); M = asm(BilinearForm(lambda u, v, w: u * v), b)
    lam = eigsh(K, k=8, M=M, sigma=-1e-6, which="LM", return_eigenvectors=False)
    f = np.sort(np.sqrt(np.abs(lam)) * C * 1e3 / (2 * np.pi))
    return dict(air_cc=float(vol), tets=int(mt.t.shape[1]), modes_Hz=[float(x) for x in f if x > 1.0])


if __name__ == "__main__":
    d = json.load(open(os.path.join(HERE, "results", "c12_warp.json")))
    out = dict(status="computed: rigid-wall internal modes, P2 FEM", chamber=dict(R=RIN, H=H, coil_R=RH))
    for k, wc in (("empty", False), ("with_coil", True)):
        t0 = time.time(); out[k] = solve(wc, 1.0, d)
        print(k, out[k]["air_cc"], out[k]["tets"], np.round(out[k]["modes_Hz"][:6]), f"{time.time()-t0:.0f}s", flush=True)
    an = sorted([1.841 * C * 1e3 / (2 * np.pi * RIN), C * 1e3 / (2 * H), 3.054 * C * 1e3 / (2 * np.pi * RIN)])
    out["empty_analytic_Hz"] = an; print("analytic empty", np.round(an))
    json.dump(out, open(os.path.join(HERE, "results", "compact_chamber3d.json"), "w"), indent=1)
