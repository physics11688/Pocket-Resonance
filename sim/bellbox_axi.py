"""Plan A, step 1: 3D (axisymmetric) check of the bell mouth + absorbing box of
a bellbox design (bellbox.py), which the 1D model treats with plane waves and
an end-mass guess (box wider than the first cross-mode cut-on, mouth close to
the box diameter).
Domain (z along the axis, mm): bell from the plane where its radius is R_IN
(plane waves there) to the mouth at z = 0; box 0 < z < box_L, r < box_d/2.
Screens: 2 mm slabs with complex density rho + r_i rho c / (j w h) (same
specific resistance as the 1D series R).  Vent: Robin condition on the
front-wall annulus with the 1D vent chain's input admittance spread over it.
P2 FEM (scikit-fem), weak form weighted by r.  Then the 3D section impedance
replaces the 1D one in the full device and the result is compared with the
trumpet (peaks, weighted log|Z| difference).  Computed, not measured.
Usage: python3 bellbox_axi.py bb150h.json -> results/bellbox_axi_<name>.json"""
import os, sys, json
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import acoustics as A, bellbox as BB, feel_robust as FR
R_IN = 12e-3; H_SCR = 2e-3; WALLT = 1.5e-3; MESH = float(os.environ.get("MESH_MM", 2.0))


def bell_profile(mouth_mm):
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1); B = r1 * x0 ** eps
    xs = np.linspace(0, Lb, 3001); r = B / (x0 + Lb - xs) ** eps
    xm = xs[np.argmax(r > mouth_mm * 5e-4) - 1] if (r > mouth_mm * 5e-4).any() else Lb
    xi = xs[np.argmax(r > R_IN)]
    sel = (xs >= xi) & (xs <= xm)
    return xs[sel] - xm, r[sel], xi, xm      # z (mouth at 0), radius


def build_mesh(p):
    import gmsh
    from skfem import MeshTri
    zb, rb, _, _ = bell_profile(p["mouth_mm"]); a_m = rb[-1]
    Rb = p["box_d_mm"] * 5e-4; L = p["box_L_mm"] * 1e-3; NS = BB.NS
    gmsh.initialize(); gmsh.option.setNumber("General.Verbosity", 1); occ = gmsh.model.occ
    k = max(1, len(zb) // 120); pts = [occ.addPoint(zb[0], 0, 0)] + [occ.addPoint(z, r, 0) for z, r in zip(zb[::k], rb[::k])]
    if pts and abs(zb[::k][-1]) > 1e-9: pts.append(occ.addPoint(0, a_m, 0))
    pts.append(occ.addPoint(0, 0, 0))
    lines = [occ.addLine(pts[i], pts[i + 1]) for i in range(len(pts) - 1)] + [occ.addLine(pts[-1], pts[0])]
    bell = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    # box split into slabs: screen i centred at z = (i+1) L / (NS+1)
    zc = [(i + 1) * L / (NS + 1) for i in range(NS)]
    cuts = sorted([0.0, L] + [c - H_SCR / 2 for c in zc] + [c + H_SCR / 2 for c in zc])
    rects = [occ.addRectangle(cuts[i], 0, 0, cuts[i + 1] - cuts[i], Rb) for i in range(len(cuts) - 1)]
    Lback = p.get("back_L_mm", 0) * 1e-3
    if Lback > 0:   # annulus around the bell (outside the 1.5 mm wall) back to the box's back wall
        sel = zb >= -Lback - 1e-9; zw, rw = zb[sel], rb[sel]
        kk = max(1, len(zw) // 60); zw, rw = np.r_[zw[::kk], 0.0], np.r_[rw[::kk], a_m]
        poly = [(z, r + WALLT) for z, r in zip(zw, rw)] + [(0.0, Rb), (-Lback, Rb)]
        if poly[0][0] > -Lback + 1e-9: poly.insert(0, (-Lback, poly[0][1]))
        pp = [occ.addPoint(z, r, 0) for z, r in poly]
        ll = [occ.addLine(pp[i], pp[(i + 1) % len(pp)]) for i in range(len(pp))]
        rects.append(occ.addPlaneSurface([occ.addCurveLoop(ll)]))
        # the rim (wall end face) at z = 0 between a_m and a_m + WALLT is a rigid boundary
    occ.fragment([(2, bell)], [(2, r) for r in rects]); occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", MESH * 1e-3); gmsh.option.setNumber("Mesh.MeshSizeMin", MESH * 2.5e-4)
    gmsh.model.mesh.generate(2)
    tags, xyz, _ = gmsh.model.mesh.getNodes(); xyz = xyz.reshape(-1, 3)
    _, _, en = gmsh.model.mesh.getElements(2); tri = en[0].reshape(-1, 3)
    pos = np.zeros(int(tags.max()) + 1, int); pos[tags] = np.arange(len(tags)); t = pos[tri]
    used = np.unique(t); remap = -np.ones(len(xyz), int); remap[used] = np.arange(len(used))
    m = MeshTri(xyz[used][:, :2].T.copy(), remap[t].T.copy()); gmsh.finalize()
    return m, zb, rb, zc, Rb, L, a_m


def section_Z(p, f):
    from skfem import Basis, ElementTriP2, BilinearForm, FacetBasis, asm, LinearForm
    from skfem.helpers import dot, grad
    m, zb, rb, zc, Rb, L, a_m = build_mesh(p); NS = BB.NS
    e = ElementTriP2(); b = Basis(m, e)
    cen = m.p[:, m.t].mean(axis=1)
    slab = -np.ones(m.t.shape[1], int)
    for i, c in enumerate(zc):
        slab[(cen[0] > c - H_SCR / 2) & (cen[0] < c + H_SCR / 2)] = i
    rr = lambda w: w.x[1]
    K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) * w.x[1]), b)
    M = asm(BilinearForm(lambda u, v, w: u * v * w.x[1]), b)
    Ks = []
    for i in range(NS):   # stiffness of each screen slab alone
        ind = np.where(slab == i)[0]
        bi = Basis(m, e, elements=ind)
        Ks.append(asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v)) * w.x[1]), bi))
    fin = m.facets_satisfying(lambda x: x[0] < zb[0] + 1e-7, boundaries_only=True)
    if p.get("back_L_mm", 0) > 0:
        fve = m.facets_satisfying(lambda x: (np.abs(x[1] - Rb) < 1e-7) & (np.abs(x[0]) < 5e-3), boundaries_only=True)
    else:
        fve = m.facets_satisfying(lambda x: (np.abs(x[0]) < 1e-7) & (x[1] > a_m + 1e-6), boundaries_only=True)
    bin_ = FacetBasis(m, e, facets=fin); bve = FacetBasis(m, e, facets=fve)
    Fin = asm(LinearForm(lambda v, w: v * w.x[1]), bin_); Ain = R_IN ** 2 / 2   # int r dr over the inlet
    Mve = asm(BilinearForm(lambda u, v, w: u * v * w.x[1]), bve)
    Ave = float(asm(LinearForm(lambda v, w: v * w.x[1]), bve).sum())   # int r dl over the vent facets
    w = 2 * np.pi * f
    # vent input impedance from the 1D chain (bellbox.vent_chain + exit radiation)
    a_exit = 1.6 * p["out_d_mm"] * 5e-4
    Tv = A.chain([BB.vent_chain(w, p), A.cyl(w, a_exit, .6 * a_exit)])
    Zr = A.z_rad(w, a_exit); Zv = (Tv[0, 0] * Zr + Tv[0, 1]) / (Tv[1, 0] * Zr + Tv[1, 1])
    out = []
    for j, wj in enumerate(w):
        k2 = (wj / A.C) ** 2
        S = K - k2 * M
        for i in range(NS):   # 1/rho_eff = 1/(rho (1 + r rho c/(j w rho h)))  -> scale relative to air
            fac = 1 / (1 + p[f"r{i+1}"] * A.C / (1j * wj * H_SCR)) - 1
            S = S + fac * Ks[i]
        Ys = 1 / (Zv[j] * 2 * np.pi * Ave)              # specific admittance on the annulus (area 2 pi Ave)
        S = S + 1j * wj * A.RHO * Ys * Mve
        # unit volume velocity U through the inlet: v = U / (2 pi Ain); rhs = j w rho v int q r
        U = 1.0; rhs = 1j * wj * A.RHO * U / (2 * np.pi * Ain) * Fin
        P = spsolve(S.tocsc(), rhs)
        pin = (Fin @ P) / Ain                         # area-mean pressure on the inlet
        out.append(pin / U)
    return np.array(out), dict(dofs=int(b.N), elements=int(m.t.shape[1]))


def section_Z1(p, f):
    """1D model of the same section (from the R_IN plane): bell -> mouth mass -> absorber shunt -> vent."""
    w = 2 * np.pi * f; zb, rb, xi, xm = bell_profile(p["mouth_mm"])
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1); B = r1 * x0 ** eps; xs = np.linspace(0, Lb, 301); mats = []; a = R_IN
    for i in range(300):
        xc = .5 * (xs[i] + xs[i + 1]); an = B / (x0 + Lb - xc) ** eps
        if xc < xi: continue
        if an > p["mouth_mm"] * 5e-4: break
        a = an; mats.append(A.cyl(w, a, Lb / 300))
    Rb = p["box_d_mm"] * 5e-4; one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    mass = np.array([[one, 1j * w * A.RHO * 0.6 * a * (1 - a / Rb) / (np.pi * a * a)], [zero, one]])
    Y = BB.absorber_Y(w, p) + (BB.back_Y(w, p, a) if p.get("back_L_mm", 0) > 0 else 0)
    shunt = np.array([[one, zero], [Y, one]]); a_exit = 1.6 * p["out_d_mm"] * 5e-4
    T = A.chain(mats + [mass, shunt, BB.vent_chain(w, p), A.cyl(w, a_exit, .6 * a_exit)]); Zr = A.z_rad(w, a_exit)
    return (T[0, 0] * Zr + T[0, 1]) / (T[1, 0] * Zr + T[1, 1])


def full_Z(p, f, Zsec=None):
    """bore up to the R_IN plane + (3D section | 1D section)."""
    w = 2 * np.pi * f
    zb, rb, xi, xm = bell_profile(p["mouth_mm"])
    BB._DR.clear(); BB._DR.update({k: p[k] for k in ("d1", "d2", "d3", "d4", "d5", "d6") if k in p})
    mats = [A.mouthpiece(w)] + BB._pipe(w, p["tune_L_mm"])
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1); B = r1 * x0 ** eps; xs = np.linspace(0, Lb, 301)
    for i in range(300):
        xc = .5 * (xs[i] + xs[i + 1])
        if xc >= xi: break
        mats.append(A.cyl(w, B / (x0 + Lb - xc) ** eps, Lb / 300))
    T = A.chain(mats)
    return (T[0, 0] * Zsec + T[0, 1]) / (T[1, 0] * Zsec + T[1, 1])


if __name__ == "__main__":
    import time
    name = sys.argv[1]; d = FR.load(name); p = dict(BB.DEFAULT); p.update(d["bb"])
    f = np.arange(80, 3000, float(os.environ.get("DF", 2.0)))
    t0 = time.time(); Z3, info = section_Z(p, f); print("3D section solved", info, round(time.time() - t0), "s", flush=True)
    # 1D section for the same split (consistency)
    m = type("M", (), {})(); m.f = f; m.w = 2 * np.pi * f
    Z1full = BB.evaluate(m, p)[0]
    Z3full = full_Z(p, f, Z3)
    import opt_c07_quiet as Q7, peak_match as PM
    zt = Q7.E.Model(f, n=140).zt
    def score(z, sh=2.5):
        zz = np.interp(f, f * 2 ** (sh / 1200), z.real) + 1j * np.interp(f, f * 2 ** (sh / 1200), z.imag)
        res = {}
        for fmax in (1450, 3000):
            s = (f >= 150) & (f < fmax); a = np.abs(zt[s]); W = np.sqrt(np.clip(a / np.median(a), .2, 20)); W /= np.sqrt(np.mean(W ** 2))
            res[f"rms_dB_150_{fmax}"] = float(np.sqrt(np.mean((W * 20 * np.log10(np.abs(zz[s]) / a)) ** 2)))
        pk = []
        for i in range(2, 9):
            s = np.where((f > 116.5 * i * .92) & (f < 116.5 * i * 1.08))[0]
            pk.append(1200 * np.log2(f[s[np.argmax(np.abs(zz[s]))]] / f[s[np.argmax(np.abs(zt[s]))]]))
        res["cents_2_8"] = np.round(pk, 1).tolist(); return res
    r1, r3 = score(Z1full), score(Z3full)
    print("1D device vs trumpet:", r1); print("3D device vs trumpet:", r3)
    out = dict(design=name, status="computed: axisymmetric P2 FEM of bell mouth + box (screens as resistive slabs), rest 1D",
               mesh=info, R_IN_mm=R_IN * 1e3, one_d=r1, three_d=r3,
               f=f[::5].tolist(), Z3_abs=np.abs(Z3full)[::5].tolist(), Z1_abs=np.abs(Z1full)[::5].tolist(), Zt_abs=np.abs(zt)[::5].tolist())
    json.dump(out, open(os.path.join(HERE, "results", "bellbox_axi_" + name.replace(".json", "") + ".json"), "w"), indent=1)
    Z1s = section_Z1(p, f)
    np.savez(os.path.join(HERE, "results", "bellbox_axi_corr_" + name.replace(".json", "") + ".npz"), f=f, Z3=Z3, Z1=Z1s)
    print("1D-section consistency: full_Z(Z1sec) vs bellbox 1D, max dB diff",
          float(np.max(np.abs(20 * np.log10(np.abs(full_Z(p, f, Z1s)) / np.abs(Z1full))))))
