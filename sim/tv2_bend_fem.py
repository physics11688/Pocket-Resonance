"""3D FEM of the main bore on its ACTUAL tv2_layout3d.py centre line vs the lossless 1D model (computed).
The 1D model may lower the inertance inside U-bends: factor 1/m, m = 1 + KAP (g - 1),
g = 2 (R/r)^2 (1 - sqrt(1 - (r/R)^2)) (uniform-pressure-drop bend, r bore radius, R bend radius).
Usage: OPENBLAS_NUM_THREADS=2 python3 tv2_bend_fem.py <design.json> <layout.json> [station spacing mm] -> results/bend_fem_<design>.json"""
import os, sys, json, time
import numpy as np
import c11_fem3d as F, bundle_bend3d as BB, tv2, tv2_layout3d as Q
HERE = os.path.dirname(os.path.abspath(__file__))


def spans(z, n):
    """(start, end, R) of each bend along the path, mm."""
    P, zb, ze, _ = Q.unpack(z, n); R = np.linalg.norm(np.diff(P, axis=0), axis=1) / 2; s = 0; za = Q.H - Q.REC; out = []
    for k in range(n - 1): s += abs(zb[k] - za); out.append((s, s + np.pi * R[k], R[k])); s += np.pi * R[k]; za = zb[k]
    return out


def eig1(a, L, sp, kap, fmax=1150.):
    s = (np.arange(int(L)) + .5) * L / int(L); r = np.interp(s, np.linspace(0, L, len(a)), a); m = np.ones_like(s)
    for s0, s1, R in sp: q = (s > s0) & (s < s1); m[q] = 1 + kap * (2 * (R / r[q]) ** 2 * (1 - np.sqrt(1 - (r[q] / R) ** 2)) - 1)
    fs = np.arange(40, fmax, .25); k = 2 * np.pi * fs / F.C * 1e-3; h = L / len(s); p = np.ones_like(fs); u = np.zeros_like(fs); kk = k / np.sqrt(1)
    for ri, mi in zip(r, m):       # lossless: k' = k / sqrt(m), Z' = Z / sqrt(m)
        c, si = np.cos(k / np.sqrt(mi) * h), np.sin(k / np.sqrt(mi) * h); Z = 1 / np.sqrt(mi) / ri ** 2; p, u = p * c - u * Z * si, u * c + p * si / Z
    i = np.nonzero(p[:-1] * p[1:] < 0)[0]; return fs[i] + .25 * p[i] / (p[i] - p[i + 1])


def disc(nc=4, nr=2, core=.55):
    """O-grid of quads on the unit disc (radius corrected so that the polygon has the circle's area)."""
    g = np.linspace(-1, 1, nc + 1); pts = [(x * core * (1 - .12 * y * y) , y * core * (1 - .12 * x * x)) for y in g for x in g]; quads = [(j * (nc + 1) + i, j * (nc + 1) + i + 1, (j + 1) * (nc + 1) + i + 1, (j + 1) * (nc + 1) + i) for j in range(nc) for i in range(nc)]
    ring = [i for i in range(nc + 1)] + [(j + 1) * (nc + 1) - 1 for j in range(1, nc + 1)] + [nc * (nc + 1) + i for i in range(nc - 1, -1, -1)] + [j * (nc + 1) for j in range(nc - 1, 0, -1)]
    m = len(ring); inner = np.array([pts[i] for i in ring]); th = np.arange(m) * 2 * np.pi / m - 3 * np.pi / 4; R = np.sqrt(np.pi / (m / 2 * np.sin(2 * np.pi / m))); outer = R * np.c_[np.cos(th), np.sin(th)]; prev = ring
    for q in range(1, nr + 1):
        x = inner + (outer - inner) * q / nr; b = len(pts); pts += [tuple(v) for v in x]; cur = list(range(b, b + m))
        quads += [(prev[k], prev[(k + 1) % m], cur[(k + 1) % m], cur[k]) for k in range(m)]; prev = cur
    return np.array(pts), np.array(quads)


def eig3(P, r, nc=4, nr=2):
    """modes of the swept tube (rigid start, p = 0 at the end), Q2 hexahedra."""
    from skfem import MeshHex, Basis, ElementHex2, BilinearForm, asm
    from skfem.helpers import dot, grad
    from scipy.sparse.linalg import eigsh
    X2, Q2 = disc(nc, nr); n2 = len(X2); T, X = F.frames(P); V = [q + ri * (X2[:, :1] * x + X2[:, 1:] * np.cross(t, x)) for q, ri, t, x in zip(P, r, T, X)]; V = np.concatenate(V).T
    # skfem hex ordering is by coordinates: build from its own unit element: nodes (0,0,0),(0,0,1),(0,1,0),(1,0,0),(0,1,1),(1,0,1),(1,1,0),(1,1,1)
    e = []
    for k in range(len(P) - 1):
        a, b, c, d = (Q2 + k * n2).T; e.append(np.c_[a, a + n2, d, b, d + n2, b + n2, c, c + n2])
    m = MeshHex(V, np.concatenate(e).T); B = Basis(m, ElementHex2(), intorder=4); K = asm(BilinearForm(lambda u, v, w: dot(grad(u), grad(v))), B); M = asm(BilinearForm(lambda u, v, w: u * v), B)
    end = P[-1]; t = T[-1]; fac = m.facets_satisfying(lambda x: abs((x.T - end) @ t) < 1e-3, boundaries_only=True); D = B.get_dofs(fac).all(); I = B.complement_dofs(D)
    lam = eigsh(K[I][:, I].tocsc(), k=14, M=M[I][:, I].tocsc(), sigma=(2 * np.pi * 400 / F.C * 1e-3) ** 2, which="LM", return_eigenvectors=False); return np.sqrt(np.sort(np.abs(lam))) * F.C * 1e3 / 2 / np.pi, m.t.shape[1], len(I), float(np.abs(M.sum())), len(fac)


if __name__ == "__main__":
    dn, ln = sys.argv[1:3]; fac = float(sys.argv[3]) if len(sys.argv) > 3 else 4.; f = dn if os.path.exists(dn) else os.path.join(HERE, "results", dn)
    p = json.load(open(f))["tv"]; z = np.array(json.load(open(ln))["z"]); n = int(p["runs"]); a = tv2.radii(p); L = p["L_mm"]
    P, r = F.stations(lambda u: Q.path(z, n, np.clip(np.asarray(u), 0, 1 - 1e-12))[0], np.linspace(0, L, len(a)), a, fac); t0 = time.time()
    f3, ne, nd, vol, nf = eig3(P, r); f3 = f3[f3 > 60]; sp = spans(z, n); print("hex", ne, "dofs", nd, "volume", round(vol), "1D", round(float(np.trapezoid(np.pi * r ** 2, np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]))), "end facets", nf, round(time.time() - t0), "s", flush=True)
    o = dict(status="computed", design=os.path.basename(dn), hexes=ne, bends=[[round(float(v), 2) for v in b] for b in sp], f3d=f3.tolist(), cents={})
    for kap in (0., .6, .8, 1.):
        f1 = eig1(a, L, sp, kap); f1 = f1[f1 > 60]; c = [round(float(1200 * np.log2(x / y)), 1) for x, y in zip(f3, f1)]; o["cents"][str(kap)] = c; print(kap, len(f3), len(f1), c, flush=True)
    json.dump(o, open(os.path.join(HERE, "results", "bend_fem_" + os.path.basename(dn)), "w"), indent=1)
