"""True 3D clearance layout of the tv2 bore: vertical runs joined by semicircular U-bends in a 66 x 164 mm body, receiver
sunk into the top.  Unknowns: run positions, bend heights, cut line y = yc of the exhaust segment (minimised).
Every pair of centre-line points must stay r1 + r2 + WALL apart (points closer than the U-bend arc along the path excluded),
every point r + WALL from the body skin and from the segment.  Geometry only (computed), not CAD.
Usage: python3 tv2_layout3d.py <design.json> [seeds] [out.json]"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tv2, tv2_layout as Y2
W, RI, H, REC = tv2.WALL, tv2.D_OUT / 2 - tv2.WALL, tv2.H_OUT, tv2.REC
RREC, DS = 5.9, 2.5


def unpack(z, n):
    return z[:2 * n].reshape(n, 2), z[2 * n:3 * n - 1], z[3 * n - 1], z[3 * n]     # xy, bend centre heights, end height, yc


def path(z, n, t):
    """centre line at fractions t of its length; returns points (len(t),3) and total length."""
    P, zb, ze, _ = unpack(z, n); D = np.diff(P, axis=0); d = np.sqrt((D * D).sum(1) + 1e-12); R = d / 2
    za = np.r_[H - REC, zb]; zz = np.r_[zb, ze]; sg = np.array([-1. if k % 2 == 0 else 1. for k in range(n)])
    run = (zz - za) * sg; seg = np.zeros(2 * n - 1); seg[0::2] = run; seg[1::2] = np.pi * R; c = np.r_[0, np.cumsum(seg)]; Lt = c[-1]
    s = t * Lt; i = np.clip(np.searchsorted(c, s, side="right") - 1, 0, 2 * n - 2); u = s - c[i]; k = i // 2; out = np.empty((len(t), 3)); a = i % 2 == 0
    out[a, :2] = P[k[a]]; out[a, 2] = za[k[a]] + sg[k[a]] * u[a]; b = ~a; kb = k[b]; th = u[b] / R[kb]
    out[b, :2] = P[kb] + D[kb] * ((1 - np.cos(th)) / 2)[:, None]; out[b, 2] = zb[kb] + sg[kb] * R[kb] * np.sin(th)
    return out, Lt


class Prob:
    def __init__(s, p):
        s.p = p; s.n = int(p.get("runs", 7)); s.L = p["L_mm"]; m = int(s.L / DS); s.t = (np.arange(m) + .5) / m; a = tv2.radii(p); s.r = np.interp(s.t, np.linspace(0, 1, len(a)), a)
        nr = int(REC / DS) + 1; s.nr = nr; s.rr = np.r_[s.r, np.full(nr, RREC)]; i, j = np.triu_indices(m + nr, 1); need = s.rr[i] + s.rr[j] + W
        S = np.r_[s.t * s.L, -np.arange(1, nr + 1) * DS]; k = abs(S[i] - S[j]) > np.pi / 2 * need * 1.03; s.i, s.j, s.need = i[k], j[k], need[k]
        s.adj = [s.n - 1]; h0 = tv2.c0_height(p) if "c0_cc" in p else None; s.ze = None if h0 is None else (H - W - h0 if s.n % 2 == 0 else W + h0)
        for x, l, d in tv2.branches(p):
            q = x * s.n; c = [int(q)] + ([round(q) - 1, round(q)] if abs(q - round(q)) < .15 else [])
            if s.n - 1 not in c: s.adj.append(min(c[0], s.n - 1))
        s.fr = [s.r[(s.t * s.n >= k) & (s.t * s.n < k + 1)].max() for k in range(s.n)]

    def pts(s, z):
        q, Lt = path(z, s.n, s.t); P0 = z[:2]; rec = np.c_[np.tile(P0, (s.nr, 1)), H - REC + np.arange(1, s.nr + 1) * DS]; return np.r_[q, rec], Lt

    def terms(s, z):
        X, Lt = s.pts(z); yc = z[-1]; d = np.linalg.norm(X[s.i] - X[s.j], axis=1); m = len(s.r)
        return dict(clear=float((d - s.need).min()), skin=float((RI - np.hypot(X[:, 0], X[:, 1]) - s.rr).min()), top=float((H - W - X[:m, 2] - s.r).min()), bottom=float((X[:m, 2] - s.r - W).min()), seg=float((yc - X[:, 1] - s.rr - W).min()), dL=float(Lt - s.L))

    def f(s, z, mu):
        X, Lt = s.pts(z); yc = z[-1]; m = len(s.r); G = np.zeros_like(X); E = 0.
        dx = X[s.i, 0] - X[s.j, 0]; dy = X[s.i, 1] - X[s.j, 1]; dz = X[s.i, 2] - X[s.j, 2]; d2 = dx * dx + dy * dy + dz * dz; k = np.nonzero(d2 < s.need ** 2)[0]
        if len(k):
            d = np.sqrt(d2[k] + 1e-9); a = s.need[k] - d; E += np.sum(a * a); v = (-2 * a / d)[:, None] * np.c_[dx[k], dy[k], dz[k]]; np.add.at(G, s.i[k], v); np.add.at(G, s.j[k], -v)
        R = np.hypot(X[:, 0], X[:, 1]) + 1e-9; a = np.maximum(0, R + s.rr - RI); E += np.sum(a * a); G[:, :2] += (2 * a / R)[:, None] * X[:, :2]
        a = np.maximum(0, X[:m, 2] + s.r + W - H); E += np.sum(a * a); G[:m, 2] += 2 * a; a = np.maximum(0, W + s.r - X[:m, 2]); E += np.sum(a * a); G[:m, 2] -= 2 * a
        a = np.maximum(0, X[:, 1] + s.rr + W - yc); E += np.sum(a * a); G[:, 1] += 2 * a; gy = -2 * a.sum(); gz = np.zeros(len(z))
        for q in s.adj:
            a = max(0., yc - (z[2 * q + 1] + s.fr[q] + W)); E += 20 * a * a; gy += 40 * a; gz[2 * q + 1] -= 40 * a
        if s.ze is not None: a = z[3 * s.n - 1] - s.ze; E += 5 * a * a; gz[3 * s.n - 1] += 10 * a
        wl = 2.; E += wl * (Lt - s.L) ** 2; h = 1e-4; g = np.zeros(len(z))
        for c in range(len(z) - 1):
            zz = z.copy(); zz[c] += h; X2, L2 = s.pts(zz); g[c] = np.sum(G * (X2 - X)) / h + 2 * wl * (Lt - s.L) * (L2 - Lt) / h
        g[-1] = gy; return yc + mu * E, mu * (g + gz) + np.r_[np.zeros(len(z) - 1), 1.]


def start2d(a):
    p, seed = a; s = Prob(p); r = np.array(s.fr); r[0] = max(r[0], RREC); yc, v, P = Y2._one((r.tolist(), seed, s.adj)); D = np.linalg.norm(np.diff(P, axis=0), axis=1)
    return float(yc), float(v), float(D.max()), P


def one(a):
    p, seed, P, yc0 = a; s = Prob(p); n = s.n; rng = np.random.default_rng(seed); r = np.array(s.fr); P = np.array(P)
    D = np.linalg.norm(np.diff(P, axis=0), axis=1); zb = np.array([W + r[k] + D[k] / 2 if k % 2 == 0 else H - W - r[k] - D[k] / 2 for k in range(n - 1)]) + rng.normal(0, 1, n - 1)
    z = np.r_[P.ravel(), zb, W + r[-1] + 3. if n % 2 else H - W - r[-1] - 3., yc0]
    for mu, it in ((.02, 40), (.3, 80), (5, 120), (100, 150)): z = minimize(s.f, z, args=(mu,), jac=True, method="L-BFGS-B", options=dict(maxiter=it)).x
    return float(z[-1]), s.terms(z), z.tolist()


def solve(p, seeds=16, pool=4, base=0):
    """seeds: number of 3D refinements, taken from the best of 40x as many 2D packings."""
    with Pool(pool) as q:
        S = q.map(start2d, [(p, base + s) for s in range(40 * seeds)], chunksize=16); S = sorted([x for x in S if x[1] < 2e-2 and x[2] < 26], key=lambda x: x[0]); T = []
        for x in S:      # keep distinct ones (mirror images have the same yc)
            if not T or x[0] - T[-1][0] > 2e-3: T.append(x)
        R = q.map(one, [(p, i, x[3], x[0]) for i, x in enumerate(T[:seeds])], chunksize=1)
    ok = [x for x in R if min(x[1][k] for k in ("clear", "skin", "top", "bottom", "seg")) > -.12 and abs(x[1]["dL"]) < 1.]
    if not ok: return dict(ok=0, tried=len(R), best=sorted([(round(min(x[1][k] for k in ("clear", "skin", "top", "bottom", "seg")), 2), round(x[0], 1), round(x[1]["dL"], 1)) for x in R], reverse=True)[:4])
    yc, t, z = min(ok, key=lambda x: x[0]); P, zb, ze, _ = unpack(np.array(z), int(p.get("runs", 7))); free = RI ** 2 * np.arccos(yc / RI) - yc * np.sqrt(RI ** 2 - yc ** 2)
    return dict(ok=len(ok), tried=len(R), yc2d=round(T[0][0], 2), y_cut=round(yc, 2), seg_cc=round(free * (H - 2 * W) * 1e-3, 1), exhaust_cc=round(tv2.exhaust_cc(p), 1), bend_R=(np.linalg.norm(np.diff(P, axis=0), axis=1) / 2).round(2).tolist(), P=P.round(3).tolist(), z_bend=zb.round(2).tolist(), z_end=round(ze, 2), margins={k: round(v, 2) for k, v in t.items()}, z=z, alts=[x[2] for x in sorted(ok, key=lambda x: x[0])])


def usable(p, z, h=.6, neck=1.5):
    """cc of air space outside the bore walls that is one connected region through necks wider than 2 * neck mm
    (voxels of h mm; exhaust tubes and branches still have to share it), and the voxel mask."""
    from scipy import ndimage as nd
    n = int(p.get("runs", 7)); m = int(p["L_mm"]); t = (np.arange(m) + .5) / m; X, _ = path(np.asarray(z), n, t); a = tv2.radii(p); r = np.interp(t, np.linspace(0, 1, len(a)), a) + W
    rec = np.c_[np.tile(X[:1, :2], (int(REC), 1)), H - REC + np.arange(int(REC))]; X = np.r_[X, rec]; r = np.r_[r, np.full(len(rec), RREC + W)]
    g = np.arange(-RI + h / 2, RI, h); zz = np.arange(W + h / 2, H - W, h); free = np.repeat((g[:, None] ** 2 + g[None] ** 2 < RI ** 2)[None], len(zz), 0)
    for (x, y, c), q in zip(X, r):
        i0, i1 = np.searchsorted(zz, [c - q, c + q]); u = np.abs(g - x) < q; v = np.abs(g - y) < q; dz = zz[i0:i1, None, None] - c
        sub = free[np.ix_(np.arange(i0, i1), u, v)]; sub &= (g[u][None, :, None] - x) ** 2 + (g[v][None, None, :] - y) ** 2 + dz ** 2 > q * q; free[np.ix_(np.arange(i0, i1), u, v)] = sub
    d = nd.distance_transform_edt(np.pad(free, 1))[1:-1, 1:-1, 1:-1] * h; core = d > neck; lab, k = nd.label(core); big = lab == (1 + np.argmax(nd.sum(core, lab, np.arange(1, k + 1))))
    return float(h ** 3 * 1e-3 * (nd.distance_transform_edt(~big) * h < neck).sum()), float(free.sum() * h ** 3 * 1e-3), (nd.distance_transform_edt(~big) * h < neck) & free, zz, g


if __name__ == "__main__":
    f = sys.argv[1]; f = f if os.path.exists(f) else os.path.join(HERE, "results", f); o = solve(json.load(open(f))["tv"], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    if len(sys.argv) > 3: json.dump(o, open(sys.argv[3], "w"))
    if "z" in o: o["usable_cc"], o["free_cc"] = (round(v, 1) for v in usable(json.load(open(f))["tv"], o["z"])[:2])
    if len(sys.argv) > 3: json.dump(o, open(sys.argv[3], "w"))
    o.pop("z", None); o.pop("alts", None); print(json.dumps(o))
