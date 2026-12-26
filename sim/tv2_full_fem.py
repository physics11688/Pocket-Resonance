"""Whole air domain of the tv2 solid (cad/cad_tv2.py air.stl) in lossless 3D FEM vs the lossless 1D model: closed-input
modes (rigid receiver mouth, p = 0 at the outlet).  Checks junction c0, partition tubes, odd-shaped chambers and bends.
Usage: python3 tv2_full_fem.py <design.json> <cad dir> [max tet volume mm3]  -> <cad dir>/full_fem.json"""
import os, sys, json, time
import numpy as np
import acoustics as A, tv2, tv2_layout3d as Q, tv2_bend_fem as BF
C = A.C


def mesh(p, cad, vmax):
    """tetrahedra of the air domain, rebuilt in memory with fewer facets (the STL round trip breaks tetgen)."""
    fn = os.path.join(cad, "air_tet.npz")
    if os.path.exists(fn): d = np.load(fn); return d["v"], d["c"]
    sys.path.insert(0, os.path.join(tv2.HERE, "..", "cad")); import cad_tv2 as K
    from multiprocessing import Pool
    with Pool(4) as P:        # first success wins (tetgen sometimes fails or crashes on a facet pattern)
        for o in P.imap_unordered(_try, [(p, cad, vmax, ns, seg, sm) for ns, seg, sm in ((300, 20, 0), (360, 24, .01), (400, 28, 0), (450, 32, .01), (500, 36, 0), (330, 24, 0), (600, 40, 0), (320, 22, .02), (340, 26, .02), (380, 26, .015), (420, 30, .02), (280, 20, .02), (260, 18, .03), (370, 24, .03), (460, 28, .03))], chunksize=1):
            if o is not None: np.savez(fn, v=o[0], c=o[1]); P.terminate(); return o
    raise RuntimeError("no mesh")


def _try(a):
    import tetgen, cad_tv2 as K
    p, cad, vmax, ns, seg, sm = a; air = K.build(p, json.load(open(os.path.join(cad, "layout.json"))), ns=ns, seg=seg)[1]; q = (air.simplify(sm) if sm else air).to_mesh64()
    try: o = tetgen.TetGen(np.asarray(q.vert_properties)[:, :3], np.asarray(q.tri_verts).astype(np.int32)).tetrahedralize(order=1, quality=True, minratio=2., mindihedral=5., maxvolume=vmax); print("mesh ok", ns, seg, sm, len(o[1]), flush=True); return o[0], o[1]
    except Exception as e: print("mesh fail", ns, seg, sm, str(e)[:60], flush=True); return None


def fem(v, c, out_r):
    from skfem import MeshTet, Basis, ElementTetP2, BilinearForm, asm
    from skfem.helpers import dot, grad
    from scipy.sparse.linalg import eigsh, splu, LinearOperator
    m = MeshTet(v.T.copy(), c.T.copy()).with_boundaries({}); B = Basis(m, ElementTetP2()); K = asm(BilinearForm(lambda u, w, _: dot(grad(u), grad(w))), B); M = asm(BilinearForm(lambda u, w, _: u * w), B)
    D = B.get_dofs(m.facets_satisfying(lambda x: x[2] < -out_r, boundaries_only=True)).all(); I = B.complement_dofs(D)
    KI, MI, s0 = K[I][:, I].tocsc(), M[I][:, I].tocsc(), (2 * np.pi * 480 / C * 1e-3) ** 2
    lu = splu((KI - s0 * MI).tocsc(), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=.01, options=dict(SymmetricMode=True))   # symmetric ordering: far less memory than the eigsh default
    lam, V = eigsh(KI, k=18, M=MI, sigma=s0, which="LM", OPinv=LinearOperator(KI.shape, lu.solve)); o = np.argsort(lam); lam, V = lam[o], V[:, o]
    X = B.doflocs[:, I]; top = X[2] > tv2.H_OUT + .99; amp = (V[top].mean(0)) ** 2        # M-normalised modes: weight of each in Z_in
    E = np.asarray(M[I][:, I].sum(1)).ravel()[:, None] * V ** 2; return np.sqrt(np.abs(lam)) * C * 1e3 / 2 / np.pi, len(I), len(D), float(M.sum() * 1e-3), amp, E, X


def one_d(p, z, extra_out=0.):
    """peaks of the nearly lossless 1D input impedance: receiver cone instead of the mouthpiece, p = 0 at the outlet."""
    f = np.arange(50, 1150, .1); eta, sp, rad, fl = A.ETA, dict(A.MP_SPEC), A.z_rad, tv2.C8.FLOW; q = dict(p, bends=[list(map(float, b)) for b in BF.spans(z, int(p["runs"]))])
    try:
        A.ETA = 1e-11; r = 1e-3 * np.array([10.7, 10.7 - .05 * Q.REC]) / 2; A.MP_SPEC.clear(); A.MP_SPEC.update(cup_r=r[0], cup_L=1e-3, cone_L=Q.REC * 1e-3 - 1e-4, throat_r=r[1], throat_L=5e-5, bb_exit_r=r[1], bb_L=5e-5)
        A.z_rad = lambda w, a, flanged=False: np.zeros_like(w, dtype=complex) + 1e-6; tv2.C8.FLOW = 0.
        class M: w = 2 * np.pi * f
        Z = abs(tv2.evaluate(M, dict(q, t2_L=q["t2_L"] + extra_out))[0])
    finally: A.ETA = eta; A.MP_SPEC.clear(); A.MP_SPEC.update(sp); A.z_rad = rad; tv2.C8.FLOW = fl
    k = np.nonzero((Z[1:-1] > Z[:-2]) & (Z[1:-1] > Z[2:]))[0] + 1; return f[k]


if __name__ == "__main__":
    dn, cad = sys.argv[1:3]; p = json.load(open(dn if os.path.exists(dn) else os.path.join(tv2.HERE, "results", dn)))["tv"]; z = np.array(json.load(open(os.path.join(cad, "layout.json")))["z"]); rep = json.load(open(os.path.join(cad, "report.json")))
    t = time.time(); v, c = mesh(p, cad, float(sys.argv[3]) if len(sys.argv) > 3 else 40.); print("mesh", v.shape, c.shape, round(time.time() - t), "s", flush=True)
    f3, n, nd, vol, amp, E, X = fem(v, c, 2.9); print("dofs", n, "outlet dofs", nd, "cc", round(vol, 1), round(time.time() - t), "s", flush=True)
    from scipy.spatial import cKDTree
    a = tv2.radii(p); u = np.linspace(0, 1 - 1e-12, 2500); P = Q.path(z, int(p["runs"]), u)[0]; d, i = cKDTree(P).query(X.T); inb = (d < np.interp(u, np.linspace(0, 1, len(a)), a)[i] + .8) | (X[2] > tv2.H_OUT - 26); bx, by, z0, z1, rb = rep["tubes_xyz"][2]; br = (np.hypot(X[0] - bx, X[1] - by) < rb + .3) & (X[2] > z0 - 1) & (X[2] < z1 + 1) & ~inb
    q = dict(p); f1 = one_d(q, z); print("1D model", f1.round(1)); cents = []
    for k, f in enumerate(f3):
        if f < 50: continue
        if k == next(j for j, g in enumerate(f3) if g >= 50):
            T = rep["tubes_xyz"]; intube = lambda t: (np.hypot(X[0] - t[0], X[1] - t[1]) < t[4] + .2) & (X[2] > t[2] - (3 if t[2] < 1 else 0)) & (X[2] < t[3] + .1); it2, it1 = intube(T[0]), intube(T[1]) & ~intube(T[0]); up = X[2] > rep["partition_z"] + tv2.WALL - .01; free = ~(inb | br | it1 | it2)
            REG = dict(t1=it1 & ~inb, t2=it2 & ~inb, c0=free & up, c1=free & ~up); print("cc", {a: round(float(np.asarray(E[:, k][b]).size), 0) for a, b in REG.items()})
        shares = {a: round(float(E[b, k].sum() / E[:, k].sum()), 2) for a, b in REG.items()}
        w = dict(bore=float(E[inb, k].sum() / E[:, k].sum()), branch=float(E[br, k].sum() / E[:, k].sum())); near = f1[np.argmin(abs(f1 - f))]; cents.append(dict(f=round(float(f), 1), re1d=round(float(1200 * np.log2(f / near)), 1), weight=round(float(amp[k] / amp.max()), 3), bore=round(w["bore"], 2), branch=round(w["branch"], 2), **shares)); print(cents[-1])
    json.dump(dict(status="computed, lossless; weight = share of each mode in the input impedance", f1d=f1.tolist(), modes=cents), open(os.path.join(cad, "full_fem.json"), "w"), indent=1)
