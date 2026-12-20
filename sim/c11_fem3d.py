"""C11 in 3D: a concrete packaging of the whole air path meshed with
boundary-fitted tetrahedra (gmsh OCC) and solved for the lossless acoustic
eigenmodes with P2 finite elements (scikit-fem); compared with the lossless
1D plane-wave model of the SAME centre-line stations (computed; not measured).

Why FEM and not voxels: a staircase voxel grid was tested first and is wrong
by 50-200 cents for diagonal tubes (r 5-10 mm, h 1-2 mm); this FEM is within
+-1 cent on the same tube tests in any direction (worklog).

Packaging (mm, z up; walls are not modelled, all boundaries rigid):
  main bore 1399 mm (r 4.95 -> 10) wound as a helix, radius 64, from z = 140
  (mouthpiece end) down to z = 8; the bleed continues as a flat spiral at
  z = 8 inward and rises into chamber 1 (r 50) from below, off-axis;
  connector: a coil (radius 20 about the axis) rising from inside chamber 1's
  top into chamber 2's bottom (off-axis, ~30 deg entry); outlet: a coil of
  radius 20 rising from inside chamber 2's top, open end = p 0.
Tubes that enter a chamber run 4 mm into it (union) so the length outside
the chamber equals the design length.
Both models: rigid wall at the bore start (input impedance peaks), p = 0 at
the outlet exit plane, NO absorber (d 2.3 mm; a 1D shunt in both models),
NO mouthpiece (1D part in both).
Usage: OPENBLAS_NUM_THREADS=4 python3 sim/c11_fem3d.py [design.json] [size_factor ...]
  -> results/c11_fem3d.json"""
import os, sys, json, time
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse.linalg import eigsh
HERE = os.path.dirname(os.path.abspath(__file__))
C = 343.2
RC, RH, OVER, RS = 50.0, 64.0, 4.0, 20.0


def smooth(x):
    x = np.clip(x, 0, 1); return x * x * (3 - 2 * x)


def ease(x):
    """0..1, zero slope at 1 (path stops turning before it rises)."""
    x = np.clip(x, 0, 1); return 1 - (1 - x) ** 2


def ease_in(x):
    x = np.clip(x, 0, 1); return x * x


def ease2(x):
    return smooth(x)


def profile_tube(d, L, pre=0.0, post=0.0):
    """(s, r): [pre straight at 1.5a] bell-mouth .75d, cylinder L, diffuser 3.43d to 1.6a, [post at 1.6a]."""
    a = d / 2; l1, l3 = .75 * d, 3.43 * d
    s = np.r_[0, pre, pre + l1, pre + l1 + L, pre + l1 + L + l3, pre + l1 + L + l3 + post]
    r = np.r_[1.5 * a, 1.5 * a, a, a, 1.6 * a, 1.6 * a]
    return s, r


def curve_len(fun, n=4000):
    P = fun(np.linspace(0, 1, n)); return np.sum(np.linalg.norm(np.diff(P, axis=0), axis=1))


def solve_len(make, target, lo=.05, hi=30.0):
    for _ in range(70):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if curve_len(make(m)) < target else (lo, m)
    return make((lo + hi) / 2)


def stations(fun, s_prof, r_prof, ds):
    u = np.linspace(0, 1, 20001); P = fun(u)
    sc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; sc *= s_prof[-1] / sc[-1]
    n = max(2, int(np.ceil(s_prof[-1] / ds)) + 1); sg = np.linspace(0, s_prof[-1], n)
    knots = np.unique(np.r_[sg, s_prof])                      # keep profile corners exact
    knots = knots[np.r_[True, np.diff(knots) > .5 * ds]] if len(knots) > 2 else knots
    knots[-1] = s_prof[-1]
    Q = np.c_[[np.interp(knots, sc, P[:, k]) for k in range(3)]].T
    return Q, np.interp(knots, s_prof, r_prof)


def build(design):
    t = design["termination"]; m = np.array(design["main"]); Lm = m[-1] * 1000; rm = m[:-1]
    h1 = t["chamber1_cc"] * 1e3 / (np.pi * RC ** 2); h2 = t["chamber2_cc"] * 1e3 / (np.pi * RC ** 2)
    z1 = 20.0; z1t = z1 + h1
    zs, ze = 140.0, 8.0
    turns = np.sqrt(Lm ** 2 - (zs - ze) ** 2) / (2 * np.pi * RH)
    helix = lambda u: np.c_[RH * np.cos(2 * np.pi * turns * (1 - u)), RH * np.sin(2 * np.pi * turns * (1 - u)), zs + (ze - zs) * u]
    smain = np.linspace(0, Lm, len(rm)); paths = []
    P, r = stations(helix, smain, rm, 5.0); paths.append(dict(name="main", P=P, r=r))
    # bleed
    sb, rb = profile_tube(t["bleed_d_mm"], t["bleed_L_mm"], post=OVER)
    mk = lambda Ph: (lambda u: np.c_[(RH - 34 * ease(u / .85)) * np.cos(-Ph * ease(u / .85)), (RH - 34 * ease(u / .85)) * np.sin(-Ph * ease(u / .85)), ze + (z1 + OVER - ze) * smooth((u - .5) / .5)])
    P, r = stations(solve_len(mk, sb[-1]), sb, rb, 3.0); paths.append(dict(name="bleed", P=P, r=r))
    # connector: coil of radius 20 about the z axis from inside chamber 1's top
    # to inside chamber 2's bottom; steeper at both ends (entry ~30 deg)
    sc, rc = profile_tube(t["conn_d_mm"], t["conn_L_mm"], pre=OVER, post=OVER)
    Hc = 60.0
    g = lambda u: u + .6 * np.sin(2 * np.pi * u) / (2 * np.pi)
    mk = lambda Ph: (lambda u: np.c_[RS * np.cos(Ph * u), RS * np.sin(Ph * u), (z1t - OVER) + Hc * g(u)])
    P, r = stations(solve_len(mk, sc[-1]), sc, rc, 3.0); paths.append(dict(name="conn", P=P, r=r))
    z2 = z1t - OVER + Hc - OVER; z2t = z2 + h2
    # outlet: coil of radius 20 rising from inside chamber 2's top; open end = p 0
    so, ro = profile_tube(t["outlet_d_mm"], t["outlet_L_mm"], pre=OVER)
    Ho = 70.0
    go = lambda u: u + .6 * np.sin(np.pi * u) / np.pi
    mk = lambda Ph: (lambda u: np.c_[RS * np.cos(Ph * u + 1.0), RS * np.sin(Ph * u + 1.0), (z2t - OVER) + Ho * go(u)])
    P, r = stations(solve_len(mk, so[-1]), so, ro, 3.0); paths.append(dict(name="outlet", P=P, r=r))
    zC = z2t - OVER + Ho
    info = dict(h1=h1, h2=h2, turns=float(turns), z=[z1, z1t, z2, z2t, zC], zs=zs,
                envelope_mm=dict(diameter=2 * (RH + rm.max()), height=zC + 1.6 * t["outlet_d_mm"] / 2 - (ze - rm.max())))
    return paths, [(z1, h1), (z2, h2)], info


def bend_ratio(p):
    """min (radius of curvature / tube radius) along a path; < ~1.3 self-intersects."""
    P = p["P"]; a, b, c = P[:-2], P[1:-1], P[2:]
    ab, bc, ca = (np.linalg.norm(x, axis=1) for x in (b - a, c - b, a - c))
    area = .5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    R = np.where(area > 1e-9, ab * bc * ca / (4 * np.maximum(area, 1e-12)), np.inf)
    return float(np.min(R / p["r"][1:-1]))


def clearance(paths, cham):
    """min gap (mm) between tube walls (air surfaces) of non-neighbouring parts
    of the paths and between tubes and chambers they do not enter."""
    from scipy.spatial import cKDTree
    pts, rad, own, sidx = [], [], [], []
    for k, p in enumerate(paths):
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p["P"], axis=0), axis=1))]
        u = np.arange(0, L[-1], 1.0); pts.append(np.c_[[np.interp(u, L, p["P"][:, j]) for j in range(3)]].T)
        rad.append(np.interp(u, L, p["r"])); own.append(np.full(len(u), k)); sidx.append(u)
    X = np.concatenate(pts); R = np.concatenate(rad); O = np.concatenate(own); S = np.concatenate(sidx)
    tree = cKDTree(X); worst = (np.inf, None)
    for i, j in tree.query_pairs(45.0):
        if O[i] == O[j] and abs(S[i] - S[j]) < 3 * (R[i] + R[j]) + 10:
            continue
        if O[i] != O[j] and (min(O[i], O[j]), max(O[i], O[j])) in ((0, 1),) and min(S[i] if O[i] == 1 else S[j], 1e9) < 30:
            continue
        g = np.linalg.norm(X[i] - X[j]) - R[i] - R[j]
        if g < worst[0]:
            worst = (g, (int(O[i]), float(S[i]), int(O[j]), float(S[j])))
    return worst


def frames(P):
    T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    X = np.zeros_like(T); a = np.cross(T[0], [0.3, 0.5, 0.81]); X[0] = a / np.linalg.norm(a)
    for i in range(1, len(T)):
        x = X[i - 1] - (X[i - 1] @ T[i]) * T[i]; X[i] = x / np.linalg.norm(x)
    return T, X


def geometry(paths, cham):
    import gmsh
    occ = gmsh.model.occ
    acc = [(3, occ.addCylinder(0, 0, z0, 0, 0, h, RC)) for z0, h in cham]
    for p in paths:                      # one smooth loft per path (chunked lofts broke the union)
        T, X = frames(p["P"]); loops = []
        for q, r, tt, xx in zip(p["P"], p["r"], T, X):
            c = occ.addCircle(*q, r, zAxis=list(tt), xAxis=list(xx)); loops.append(occ.addCurveLoop([c]))
        v = occ.addThruSections(loops, makeSolid=True, makeRuled=False)
        acc, _ = occ.fuse(acc, v); occ.synchronize()
    out = acc
    return out


def mesh(paths, factor):
    import gmsh
    from skfem import MeshTet
    allP = np.concatenate([p["P"] for p in paths]); allr = np.concatenate([p["r"] for p in paths]); tree = cKDTree(allP)
    def size(dim, tag, x, y, z, lc):
        d, i = tree.query([x, y, z]); r = allr[i]
        return float(factor * (np.clip(r / 1.5, 1.0, 3.0) if d < r + 4 else 5.0))
    gmsh.model.mesh.setSizeCallback(size)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0); gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
    gmsh.model.mesh.generate(3)
    tags, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
    _, _, en = gmsh.model.mesh.getElements(3); tet = en[0].reshape(-1, 4)
    pos = np.zeros(int(tags.max()) + 1, int); pos[tags] = np.arange(len(tags)); t = pos[tet]
    used = np.unique(t); remap = -np.ones(len(xyz), int); remap[used] = np.arange(len(used))
    return MeshTet(xyz[used].T.copy(), remap[t].T.copy())


def eig3d(mt, exit_pt, exit_t, exit_r, fmax=1150.0):
    from skfem import Basis, ElementTetP2, BilinearForm, asm
    from skfem.helpers import dot, grad
    lap = BilinearForm(lambda u, v, w: dot(grad(u), grad(v))); mass = BilinearForm(lambda u, v, w: u * v)
    b = Basis(mt, ElementTetP2()); K = asm(lap, b); M = asm(mass, b)
    def is_exit(x):
        y = x.T - exit_pt; ax = y @ exit_t
        return (np.abs(ax) < 0.05) & (np.linalg.norm(y - ax[:, None] * exit_t, axis=1) <= exit_r + .05)
    fac = mt.facets_satisfying(is_exit); D = b.get_dofs(fac).all(); I = b.complement_dofs(D)
    lam, vec = eigsh(K[I][:, I], k=30, M=M[I][:, I], sigma=(2 * np.pi * 450 / C * 1e-3) ** 2, which="LM")
    o = np.argsort(lam); lam, vec = lam[o], vec[:, o]
    f = np.sqrt(np.abs(lam)) * C * 1e3 / (2 * np.pi); keep = f < fmax
    # where each mode lives: share of (potential) energy p^2 per region (nodal lumping on P2 dofs)
    xd = b.doflocs[:, I].T; regions = region_of(xd)
    w = np.asarray(M[I][:, I].sum(axis=1)).ravel()
    share = [{k: float(np.sum(w[regions == k] * vec[regions == k, j] ** 2) / np.sum(w * vec[:, j] ** 2)) for k in REGIONS}
             for j in np.where(keep)[0]]
    return f[keep], len(I), int(len(fac)), share


REGIONS = ("main", "bleed", "ch1", "conn", "ch2", "outlet")
_REG = {}


def region_of(X):
    """nearest centre line (or inside a chamber cylinder) for each point."""
    paths, cham = _REG["paths"], _REG["cham"]
    best = np.full(len(X), np.inf); lab = np.empty(len(X), object)
    for p in paths:
        d, i = cKDTree(p["P"]).query(X); d = d - p["r"][i]
        m = d < best; best[m] = d[m]; lab[m] = p["name"]
    rr = np.hypot(X[:, 0], X[:, 1])
    for name, (z0, h) in zip(("ch1", "ch2"), cham):
        m = (rr < RC - 1) & (X[:, 2] > z0 + 1) & (X[:, 2] < z0 + h - 1); lab[m] = name
    return lab


def eig1d(paths, cham, fmax=1150.0):
    segs = []
    for p in paths:
        L = np.linalg.norm(np.diff(p["P"], axis=0), axis=1); r = p["r"]
        for Li, ra, rb in zip(L, r[:-1], r[1:]):
            k = max(1, int(Li / .5)); rr = ra + (rb - ra) * (np.arange(k) + .5) / k
            segs += [(Li / k, x) for x in rr]
        if p["name"] in ("bleed", "conn"):
            h = cham[0][1] if p["name"] == "bleed" else cham[1][1]
            segs += [(h / 20, RC)] * 20
    segs = np.array(segs)
    def D(f):
        k = 2 * np.pi * f / C * 1e-3; c, s = np.cos(k * segs[:, 0]), np.sin(k * segs[:, 0]); Z = 1 / (np.pi * segs[:, 1] ** 2)
        T = np.eye(2, dtype=complex)
        for ci, si, zi in zip(c, s, Z):
            T = T @ np.array([[ci, 1j * zi * si], [1j * si / zi, ci]])
        return T[1, 1].real
    fs = np.arange(30, fmax, 1.0); v = np.array([D(f) for f in fs]); roots = []
    for i in np.where(np.sign(v[:-1]) != np.sign(v[1:]))[0]:
        a, b = fs[i], fs[i + 1]
        for _ in range(40):
            mid = (a + b) / 2; a, b = (mid, b) if np.sign(D(mid)) == np.sign(D(a)) else (a, mid)
        roots.append((a + b) / 2)
    return np.array(roots)


if __name__ == "__main__":
    import gmsh
    fn = next((a for a in sys.argv[1:] if a.endswith(".json")), "c11_feel_b.json")
    facs = [float(a) for a in sys.argv[1:] if not a.endswith(".json")] or [1.0]
    d = json.load(open(fn if os.path.isabs(fn) else os.path.join(HERE, "results", fn)))
    paths, cham, info = build(d); _REG.update(paths=paths, cham=cham)
    f1 = eig1d(paths, cham); print("1D", np.round(f1, 1), flush=True)
    po = paths[-1]; e = po["P"][-1]; et = po["P"][-1] - po["P"][-2]; et /= np.linalg.norm(et)
    out = dict(status="computed: lossless P2 FEM on boundary-fitted tets vs lossless 1D of the same stations; no absorber, no MP",
               design=os.path.basename(fn), info=info, f1d=f1.tolist(), runs={})
    for fac in facs:
        t0 = time.time(); gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 1)
        gmsh.option.setNumber("General.NumThreads", 4); gmsh.option.setNumber("Mesh.MaxNumThreads3D", 4)
        geometry(paths, cham); mt = mesh(paths, fac)
        vol = float(sum(gmsh.model.occ.getMass(3, v[1]) for v in gmsh.model.getEntities(3))) / 1e3
        gmsh.finalize(); tm = time.time() - t0
        f3, ndof, nf, share = eig3d(mt, e, et, po["r"][-1])
        print(f"size x{fac}: tets {mt.t.shape[1]}, dofs {ndof}, exit facets {nf}, air {vol:.1f} cc, mesh {tm:.0f}s total {time.time()-t0:.0f}s", flush=True)
        print("3D", np.round(f3, 1), flush=True)
        for fi, sh in zip(f3, share):
            print(f"   {fi:7.1f} Hz  " + " ".join(f"{k}:{v:.2f}" for k, v in sh.items() if v > .05), flush=True)
        out["runs"][str(fac)] = dict(tets=int(mt.t.shape[1]), dofs=ndof, air_cc=vol, f3d=f3.tolist(), energy_share=share)
        json.dump(out, open(os.path.join(HERE, "results", "c11_fem3d.json"), "w"), indent=1)
