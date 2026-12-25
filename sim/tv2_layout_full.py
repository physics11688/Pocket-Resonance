"""3D clearance layout of runs AND exhaust tubes AND branch together (even number of runs, plain exhaust t1/t2, one branch).
Extends tv2_layout3d.Prob: three vertical tubes are extra obstacles with free xy: t2 (straight down through the bottom face, no elbow), t1 (hangs
below the partition), branch (parallel to the last run, axis within reach of its foot).  Objective: all walls >= WALL.
Usage: python3 tv2_layout_full.py <design.json> [seeds] [out.json]"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tv2, tv2_layout3d as Q
W, RI, H, REC = tv2.WALL, tv2.D_OUT / 2 - tv2.WALL, tv2.H_OUT, tv2.REC
LAT = 1.0          # the branch axis may sit up to this much (mm) beyond wall contact with its run
LV = 4.0          # part of the branch length taken by its short side hole (from the bore wall to the branch axis; checked with 3D FEM)
WYC = float(os.environ.get("WYC", 1.5))      # pull of the cut line y = yc: keeps the free space in one piece
WT2 = float(os.environ.get("WT2", 0))      # push t2 / branch into the corner of the free segment, so that c1 stays one column
WBR = float(os.environ.get("WBR", .3))
WY = float(os.environ.get("WY", 1.))


def extents(p, foot, ze):
    """z ranges and radii of t2, t1, branch for the bore end at ze (= top of the partition) and the branch foot point."""
    (t1, t2), _ = tv2.tubes(p); x, l, d = tv2.branches(p)[0]; zp = ze - W; up = (zp - foot[2]) > (foot[2] - W); lv = l - LV
    b = (foot[2], min(foot[2] + lv, zp - W - 1)) if up else (max(foot[2] - lv, 2 * W), foot[2]); return [(0., t2[1], t2[0] / 2), (ze - t1[1], ze, t1[0] / 2), (b[0], b[1], d / 2)]


class Prob(Q.Prob):
    def __init__(s, p):
        super().__init__(p); s.xb = tv2.branches(p)[0][0]; s.m = len(s.r)

    def setup(s, z):
        """freeze tube z ranges, build the pair list."""
        foot = Q.path(z[:s.nz], s.n, np.array([s.xb]))[0][0]; s.ext = extents(s.p, foot, s.ze); s.tz = [np.arange(a, b + 1.2, 2.5).clip(a, b) for a, b, _ in s.ext]
        rr = np.r_[s.rr, np.concatenate([np.full(len(t), e[2]) for t, e in zip(s.tz, s.ext)])]; own = np.r_[np.zeros(len(s.rr), int), np.concatenate([np.full(len(t), k + 1) for k, t in enumerate(s.tz)])]
        N = len(s.rr); i, j = np.triu_indices(len(rr), 1); need = rr[i] + rr[j] + W; S = np.r_[s.t * s.L, -np.arange(1, s.nr + 1) * Q.DS, np.zeros(len(rr) - N)]
        k = np.where(j < N, abs(S[i] - S[j]) > np.pi / 2 * need * 1.03, own[i] != own[j]); s.i, s.j, s.need, s.ra, s.own = i[k], j[k], need[k], rr, own; s.rb_run = np.interp(s.xb, s.t, s.r)

    @property
    def nz(s): return 3 * s.n + 1

    def pts(s, z):
        X, Lt = Q.Prob.pts(s, z[:s.nz]); q = z[s.nz:].reshape(3, 2); return np.r_[X] if not hasattr(s, "tz") else np.r_[X, np.concatenate([np.c_[np.tile(q[k], (len(t), 1)), t] for k, t in enumerate(s.tz)])], Lt

    def reach(s, z):
        d = z[s.nz + 4:s.nz + 6] - z[2 * (s.n - 1):2 * s.n]; return np.linalg.norm(d) - (s.rb_run + s.ext[2][2] + W + LAT), d

    def f(s, z, mu):
        X, Lt = s.pts(z); m = s.m; G = np.zeros_like(X); E = 0.; yc = z[s.nz - 1]; gz = np.zeros(len(z))
        D = X[s.i] - X[s.j]; d2 = np.einsum("ij,ij->i", D, D); k = np.nonzero(d2 < s.need ** 2)[0]
        if len(k): d = np.sqrt(d2[k] + 1e-9); a = s.need[k] - d; E += a @ a; v = (-2 * a / d)[:, None] * D[k]; np.add.at(G, s.i[k], v); np.add.at(G, s.j[k], -v)
        R = np.hypot(X[:, 0], X[:, 1]) + 1e-9; a = np.maximum(0, R + s.ra - RI); E += a @ a; G[:, :2] += (2 * a / R)[:, None] * X[:, :2]
        a = np.maximum(0, X[:m, 2] + s.r + W - H); a[-4:] = 0; E += a @ a; G[:m, 2] += 2 * a; a = np.maximum(0, W + s.r - X[:m, 2]); E += a @ a; G[:m, 2] -= 2 * a
        N = len(s.rr); a = np.maximum(0, X[:N, 1] + s.rr + W - yc); wy = WY; E += wy * a @ a; G[:N, 1] += 2 * wy * a; gz[s.nz - 1] -= 2 * wy * a.sum()
        if getattr(s, 'inb', 0): a = max(0., z[s.nz + 1] + s.ext[0][2] + W - yc); E += 20 * WY * a * a; gz[s.nz + 1] += 40 * WY * a; gz[s.nz - 1] -= 40 * WY * a      # t2 inside the bundle
        q = 3 * s.n - 1; a = z[q] - s.ze; E += 5 * a * a; gz[q] += 10 * a; c, d = s.reach(z)
        if c > 0: E += 20 * c * c; v = 40 * c * d / np.linalg.norm(d); gz[s.nz + 4:s.nz + 6] += v; gz[2 * (s.n - 1):2 * s.n] -= v
        wl = 2.; E += wl * (Lt - s.L) ** 2; g = np.zeros(len(z)); h = 1e-4; GN = G[:N]; X0 = X[:N]
        for c in range(s.nz - 1): zz = z[:s.nz].copy(); zz[c] += h; X2, L2 = Q.Prob.pts(s, zz); g[c] = np.sum(GN * (X2 - X0)) / h + 2 * wl * (Lt - s.L) * (L2 - Lt) / h
        o = N
        for k, t in enumerate(s.tz): g[s.nz + 2 * k:s.nz + 2 * k + 2] = G[o:o + len(t), :2].sum(0); o += len(t)
        g = mu * (g + gz); g[s.nz - 1] += WYC; g[s.nz + 1] += WT2; g[s.nz + 5] += WBR; return WYC * yc + WT2 * z[s.nz + 1] + WBR * z[s.nz + 5] + mu * E, g

    def terms(s, z):
        X, Lt = s.pts(z); d = np.linalg.norm(X[s.i] - X[s.j], axis=1) - s.need; m = s.m
        return dict(clear=float(d.min()), skin=float((RI - np.hypot(X[:, 0], X[:, 1]) - s.ra).min()), top=float((H - W - X[:m - 4, 2] - s.r[:-4]).min()), bottom=float((X[:m, 2] - s.r - W).min()), reach=float(-s.reach(z)[0]), end=float(-abs(z[3 * s.n - 1] - s.ze)), dL=float(Lt - s.L))


def one(a):
    p, seed, P, yc0 = a; s = Prob(p); s.inb = seed % 2; n = s.n; rng = np.random.default_rng(seed); r = np.array(s.fr); P = np.array(P); D = np.linalg.norm(np.diff(P, axis=0), axis=1)
    zb = np.array([W + r[k] + D[k] / 2 if k % 2 == 0 else H - W - r[k] - D[k] / 2 for k in range(n - 1)]); z = np.r_[P.ravel(), zb, s.ze, yc0]
    g = np.arange(-30, 30.1, 1.); G = np.array(np.meshgrid(g, g)).reshape(2, -1).T; (t1, t2), _ = tv2.tubes(p); rad = [t2[0] / 2, t1[0] / 2, tv2.branches(p)[0][2] / 2]; ob = [(q, ri) for q, ri in zip(P, r)]; xy = []
    for k in range(3):       # greedy: roomiest spot, a random one of the best few
        c = np.minimum(RI - np.hypot(*G.T), np.min([np.hypot(*(G - q).T) - ri - W for q, ri in ob], axis=0)) - rad[k]
        if k == 2: c -= .5 * np.maximum(0, np.hypot(*(G - P[-1]).T) - r[-1] - rad[2] - W)
        b = G[np.argsort(-c)[rng.integers(0, 12)]]; xy.append(b); ob.append((b, rad[k]))
    z = np.r_[z, np.concatenate(xy)]
    for mu, it in ((.02, 40), (.3, 80), (5, 120), (100, 200)): s.setup(z); z = minimize(s.f, z, args=(mu,), jac=True, method="L-BFGS-B", options=dict(maxiter=it)).x
    s.setup(z); z = minimize(s.f, z, args=(300,), jac=True, method="L-BFGS-B", options=dict(maxiter=60)).x; return float(z[s.nz - 1]), s.terms(z), z.tolist(), [list(map(float, e)) for e in s.ext]


def compact(p, z, ext, neck=3., h=.8):
    """cc of c1 (below the partition, tubes removed) that hangs together through necks wider than 2 * neck mm."""
    from scipy import ndimage as nd
    n = int(p["runs"]); nz = 3 * n + 1; m, zz, g = Q.usable(p, np.array(z[:nz]), h=h, neck=.8)[2:]; m = m.copy(); X, Y = np.meshgrid(g, g, indexing="ij")
    for (x, y), (a, b, r) in zip(np.array(z[nz:]).reshape(3, 2), ext): m[(zz > a - W) & (zz < b + W)] &= ~((X - x) ** 2 + (Y - y) ** 2 < (r + W) ** 2)
    m = m[zz < z[3 * n - 1] - W]; d = nd.distance_transform_edt(np.pad(m, 1))[1:-1, 1:-1, 1:-1] * h; lab, k = nd.label(d > neck)
    if not k: return 0.
    big = lab == 1 + np.argmax(np.bincount(lab.ravel())[1:]); return float((nd.distance_transform_edt(~big) * h < neck).sum() * h ** 3 * 1e-3)


def c1_mode(p, z, ext):
    """first mode (Hz) of c1 as it would be printed, and the score of the design with 3D chambers: high mode = no necks."""
    import tv2_ports as TP, tv2_asbuilt as AB, tv2_bend_fem as BF, tv2_tune as TU
    n = int(p["runs"]); nz = 3 * n + 1; lay = dict(z=list(z[:nz]), tubes_xy=np.array(z[nz:]).reshape(3, 2).tolist(), tubes_ext=ext)
    try:
        q, rep = TP.ports(p, lay, 1.5); q["bends"] = [list(map(float, b)) for b in BF.spans(np.array(lay["z"]), n)]; q["c0_cc"], q["c1_cc"] = map(float, rep["chambers_cc"]); m = AB.metrics(q); m["dc"] = max(m["ratio"])
        vis = sorted((round(float(np.sqrt(l) * 343.4 / 2 / np.pi)), round(abs(g[0]) * (q["c1_cc"] * 1e-6) ** .5, 2)) for l, g in zip(q["c1_port"]["lam"], q["c1_port"]["f"]) if l > 1 and abs(g[0]) * (q["c1_cc"] * 1e-6) ** .5 > .15)
        return dict(f=[v[0] for v in vis[:3]] or [2000], vis=vis[:4], flow=rep["c1_flow"], score=round(TU.score(m, -16.), 1), cents=m["cents"], dh=m["dh"], loud=m["loud"], cc=rep["chambers_cc"], lay=lay)
    except Exception as e: return dict(f=[0], score=99., err=repr(e)[:80], lay=lay)


def solve(p, seeds=16, pool=4):
    with Pool(pool) as q:
        S = q.map(Q.start2d, [(p, s) for s in range(640)], chunksize=16); S = sorted([x for x in S if x[1] < 2e-2 and x[2] < 26], key=lambda x: x[0]); T = []
        for x in S:
            if not T or x[0] - T[-1][0] > 2e-3: T.append(x)
        R = q.map(one, [(p, i, T[i % min(len(T), 12)][3], T[i % min(len(T), 12)][0]) for i in range(seeds)], chunksize=1)
    n = int(p["runs"]); mg = lambda t: min(v for k, v in t.items() if k != "dL"); R.sort(key=lambda x: -mg(x[1])); ok = [x for x in R if mg(x[1]) > -.12 and abs(x[1]["dL"]) < 1]; o = dict(ok=len(ok), tried=len(R), worst=[round(mg(x[1]), 2) for x in R[:4]])
    if ok:                     # rank by the compact chamber volume (voxels, necks >= 6 mm)
        with Pool(pool) as q: V = q.starmap(compact, [(p, x[2], x[3]) for x in ok])
        o["compact_c1_cc"] = sorted([round(v, 1) for v in V], reverse=True)[:5]; b = ok[int(np.argmax(V))]
        if os.environ.get("MODES"):
            with Pool(pool) as q: V = q.starmap(c1_mode, [(p, x[2], x[3]) for x in ok], chunksize=1)
            with open(os.environ["MODES"], "a") as fo:
                for v in V: fo.write(json.dumps(v) + "\n")
            k = int(np.argmax([v["f"][0] for v in V])); b = ok[k]; o["modes"] = sorted([(v["f"][0], v["score"]) for v in V], reverse=True)
    else: b = R[0]
    z = b[2]; nz = 3 * n + 1; sp = np.linalg.norm(np.diff(np.array(z[:2 * n]).reshape(n, 2), axis=0), axis=1) / 2
    o.update(margins={k: round(v, 2) for k, v in b[1].items()}, bend_R=sp.round(2).tolist(), z=z[:nz], tubes_xy=np.array(z[nz:]).reshape(3, 2).tolist(), tubes_ext=b[3]); return o


if __name__ == "__main__":
    f = sys.argv[1]; f = f if os.path.exists(f) else os.path.join(HERE, "results", f); o = solve(json.load(open(f))["tv"], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
    if len(sys.argv) > 3: json.dump(o, open(sys.argv[3], "w"))
    o.pop("z"); print(json.dumps(o))
