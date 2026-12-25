"""3D two-port models of the two exhaust chambers, taken from the printable solid.

Each chamber is cut into voxels; a finite-volume Laplacian with rigid walls gives its modes, and the flow enters/leaves
through the real tube mouths.  Pressure averaged over a mouth: p_i = j w rho G_ij(k^2) U_j,
G_ij = sum_n f_ni f_nj / (lam_n - k^2) + residual (SI units).  Stored in the design as p["c0_port"], p["c1_port"]
(keys lam, f, res); tv2.evaluate then uses them instead of lumped volumes and end corrections.
Usage: python3 tv2_ports.py <design.json> <layout.json> <out.json> [h mm]"""
import json, os, sys
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu, LinearOperator, eigsh
from scipy.sparse.csgraph import connected_components
import tv2
sys.path.insert(0, os.path.join(tv2.HERE, "..", "cad"))


def voxels(M, h):
    """boolean grid (cell centres) of a manifold solid"""
    from matplotlib.path import Path
    b = np.array(M.bounding_box()); x, y, z = [np.arange(b[i] + h / 2, b[i + 3], h) for i in range(3)]; X, Y = np.meshgrid(x, y, indexing="ij"); q = np.c_[X.ravel(), Y.ravel()]; m = np.zeros((len(x), len(y), len(z)), bool)
    for k, zz in enumerate(z):
        for poly in M.slice(float(zz)).to_polygons(): m[:, :, k] ^= Path(np.array(poly)).contains_points(q).reshape(X.shape)
    return m, x, y, z


def port(M, mouths, h=1.0, nm=10, f0=500., info=None):
    """mouths = [(x, y, z, r, sign)]: disc at height z, chamber on the side sign (+1 above, -1 below)."""
    m, x, y, z = voxels(M, h); idx = -np.ones(m.shape, int); idx[m] = np.arange(m.sum()); n = m.sum(); I, J = [], []
    for ax in range(3):
        a = np.moveaxis(idx, ax, 0); p, q = a[:-1].ravel(), a[1:].ravel(); k = (p >= 0) & (q >= 0); I.append(p[k]); J.append(q[k])
    I, J = np.concatenate(I), np.concatenate(J); g = coo_matrix((np.ones(len(I)), (I, J)), (n, n)); lab = connected_components(g, False)[1]; keep = lab == np.argmax(np.bincount(lab)); new = np.cumsum(keep) - 1; ok = keep[I]; I, J = new[I[ok]], new[J[ok]]; nn = int(keep.sum())
    hm = h * 1e-3; e = np.ones(len(I)) * hm; K = coo_matrix((np.r_[-e, -e, e, e], (np.r_[I, J, I, J], np.r_[J, I, I, J])), (nn, nn)).tocsc(); vol = M.volume() * 1e-9; dv = vol / nn     # cells rescaled to the exact volume
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij"); c = np.c_[X[m], Y[m], Z[m]][keep]; q = np.zeros((nn, len(mouths)))
    for j, (a, b, zz, r, s) in enumerate(mouths):
        d = np.hypot(c[:, 0] - a, c[:, 1] - b) < r; w = (c[:, 2] - zz) * s; k = d & (w > -.5 * h); lev = np.full(m.shape[:2], np.inf); ix = np.round((c[:, :2] - [x[0], y[0]]) / h).astype(int); np.minimum.at(lev, (ix[k, 0], ix[k, 1]), w[k])
        k &= (w <= lev[ix[:, 0], ix[:, 1]] + 1e-6) & (w < 1.6 * r); assert k.any(), "mouth not on the chamber"; q[k, j] = 1. / k.sum()
    s0 = (2 * np.pi * f0 / tv2.A.C) ** 2; lu = splu((K - s0 * dv * diags(np.ones(nn))).tocsc()); lam, V = eigsh(K / dv, k=nm, sigma=s0, which="LM", OPinv=LinearOperator((nn, nn), lambda b: lu.solve(np.asarray(b, float)) * dv)); V = V / np.sqrt(dv)
    if info is not None:       # slow flow mouth 0 -> mouth 1: how narrow is the way, compared with the mouth 1?
        u = lu.solve(q[:, 0] - q[:, 1]) if False else splu((K + 1e-6 * dv * diags(np.ones(nn))).tocsc()).solve(q[:, 0] - q[:, 1]); v2 = np.zeros((nn, 3)); fl = np.abs(u[I] - u[J]) / hm; ax = np.argmax(np.abs(c[I] - c[J]), 1)
        np.maximum.at(v2, (I, ax), fl); np.maximum.at(v2, (J, ax), fl); sp = np.linalg.norm(v2, axis=1); far = np.min([np.linalg.norm(c - np.array(k[:3]), axis=1) - 1.2 * k[3] for k in mouths], 0) > 0; S1 = np.pi * (mouths[1][3] * 1e-3) ** 2
        order = np.argsort(-u); nb = 60; ub = u[order]; e = np.linspace(ub[0], ub[-1], nb + 1); b = np.clip(np.digitize(-u, -e) - 1, 0, nb - 1); ds = np.bincount(b, sp * hm ** 3, nb); vm = np.abs(np.diff(e)) / np.maximum(ds, 1e-12) * S1      # flux-mean speed per potential step, unit flow
        s = np.cumsum(ds) * 1e3; mid = (s > 1.2 * mouths[0][3]) & (s < s[-1] - 1.2 * mouths[1][3])
        info.update(path_mm=round(float(s[-1]), 1), mid_speed=round(float(vm[mid].max()), 2) if mid.any() else 0., speeds=[round(float(np.interp(x, s, vm)), 2) for x in np.linspace(2, s[-1] - 2, 9)])
    F = V.T @ q; full = q.T @ lu.solve(q); lam = np.where(abs(lam) < 1e-3, 0., lam); res = full - (F.T / (lam - s0)) @ F
    return dict(lam=lam.tolist(), f=F.tolist(), res=res.tolist(), cells=nn)


def abcd(P, w, RHO, C, Q=60.):
    """chain matrix (4, n) of a chamber, mouth 0 -> mouth 1; Q = wall losses."""
    k2 = (w / C) ** 2 * (1 - 1j / Q); F = np.array(P["f"]); lam = np.array(P["lam"]); D = 1 / (lam[:, None] - k2); G = lambda i, j: P["res"][i][j] + (F[:, i, None] * F[:, j, None] * D).sum(0)
    s = 1j * w * RHO; a, b, d = s * G(0, 0), s * G(0, 1), s * G(1, 1); return np.array([a / b, (a * d - b * b) / b, 1 / b, d / b])


def ports(p, lay, h=1.0):
    import cad_tv2 as C
    keep = {}; rep = C.build(p, lay, ns=500, seg=32, keep=keep)[2]; t = rep["tubes_xyz"]; e = keep["bore_end"]; r8 = float(tv2.radii(p)[-1]); q = dict(p)
    q["c0_port"] = port(keep["c0"], [(e[0], e[1], e[2], r8, 1), (t[1][0], t[1][1], t[1][3], p["t1_d"] / 2, 1)], h * .75)
    q["c1_port"] = port(keep["c1"], [(t[1][0], t[1][1], t[1][2], p["t1_d"] / 2, -1), (t[0][0], t[0][1], t[0][3], p["t2_d"] / 2, 1)], h, info=rep.setdefault("c1_flow", {})); q["c1_loss"] = rep["c1_flow"]["mid_speed"] ** 2; return q, rep


if __name__ == "__main__":
    import time
    d = json.load(open(sys.argv[1] if os.path.exists(sys.argv[1]) else os.path.join(tv2.HERE, "results", sys.argv[1]))); lay = json.load(open(sys.argv[2])); t = time.time(); q, rep = ports(d["tv"], lay, float(sys.argv[4]) if len(sys.argv) > 4 else 1.)
    print("c1 slow flow (speeds relative to the mean speed in t2)", rep["c1_flow"])
    for k in ("c0_port", "c1_port"): print(k, q[k]["cells"], "modes Hz", (np.sqrt(np.abs(np.sort(q[k]["lam"]))) * 343 / 2 / np.pi).round()[:6])
    print(round(time.time() - t, 1), "s"); json.dump(dict(d, tv=q), open(sys.argv[3], "w"), indent=1)
