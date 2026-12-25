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
        s.adj = [s.n - 1]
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
        wl = 2.; E += wl * (Lt - s.L) ** 2; h = 1e-4; g = np.zeros(len(z))
        for c in range(len(z) - 1):
            zz = z.copy(); zz[c] += h; X2, L2 = s.pts(zz); g[c] = np.sum(G * (X2 - X)) / h + 2 * wl * (Lt - s.L) * (L2 - Lt) / h
        g[-1] = gy; return yc + mu * E, mu * (g + gz) + np.r_[np.zeros(len(z) - 1), 1.]


def one(a):
    p, seed = a; s = Prob(p); n = s.n; rng = np.random.default_rng(seed); r = np.array(s.fr); r[0] = max(r[0], RREC); yc0, _, P = Y2._one((r.tolist(), seed, s.adj)); P = np.array(P)
    D = np.linalg.norm(np.diff(P, axis=0), axis=1); zb = np.array([W + r[k] + D[k] / 2 if k % 2 == 0 else H - W - r[k] - D[k] / 2 for k in range(n - 1)]) + rng.normal(0, 1, n - 1)
    z = np.r_[P.ravel(), zb, W + r[-1] + 3., yc0]
    if yc0 > 12 or D.max() > 26: return None
    for mu, it in ((.02, 40), (.3, 80), (5, 120), (100, 150)): z = minimize(s.f, z, args=(mu,), jac=True, method="L-BFGS-B", options=dict(maxiter=it)).x
    return float(z[-1]), s.terms(z), z.tolist()


def solve(p, seeds=60, pool=4, base=0):
    with Pool(pool) as q: R = [x for x in q.map(one, [(p, base + s) for s in range(seeds)], chunksize=1) if x]
    ok = [x for x in R if min(x[1][k] for k in ("clear", "skin", "top", "bottom", "seg")) > -.12 and abs(x[1]["dL"]) < 1.]
    if not ok: return dict(ok=0, tried=len(R), best=sorted([(round(min(x[1][k] for k in ("clear", "skin", "top", "bottom", "seg")), 2), round(x[0], 1), round(x[1]["dL"], 1)) for x in R], reverse=True)[:4])
    yc, t, z = min(ok, key=lambda x: x[0]); P, zb, ze, _ = unpack(np.array(z), int(p.get("runs", 7))); free = RI ** 2 * np.arccos(yc / RI) - yc * np.sqrt(RI ** 2 - yc ** 2)
    return dict(ok=len(ok), tried=len(R), y_cut=round(yc, 2), seg_cc=round(free * (H - 2 * W) * 1e-3, 1), exhaust_cc=round(tv2.exhaust_cc(p), 1), bend_R=(np.linalg.norm(np.diff(P, axis=0), axis=1) / 2).round(2).tolist(), P=P.round(3).tolist(), z_bend=zb.round(2).tolist(), z_end=round(ze, 2), margins={k: round(v, 2) for k, v in t.items()}, z=z)


if __name__ == "__main__":
    f = sys.argv[1]; f = f if os.path.exists(f) else os.path.join(HERE, "results", f); o = solve(json.load(open(f))["tv"], int(sys.argv[2]) if len(sys.argv) > 2 else 60)
    if len(sys.argv) > 3: json.dump(o, open(sys.argv[3], "w"))
    o.pop("z", None); print(json.dumps(o))
