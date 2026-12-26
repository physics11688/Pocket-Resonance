"""Leaks at the seam between body and cap (computed, 1D network): every air passage that crosses the seam plane is a node;
a uniform gap g joins each node to its neighbours and to the outside (viscous slit with inertance, shape factor from the
real cross-section).  Old flat seam (z = 143.2) against the tongue-and-groove seam (z = 138.5, longer path).
Also the effect of the thickened walls (necks) at the new seam.  Usage: python3 seam_leak.py -> results/seam_leak.json"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1"); sys.path.insert(0, "../cad")
import numpy as np, tv2, tv2_layout3d as Q, tv2_ease as E, tv2_screen as SC, feel_robust as FR, cad_tv2 as C
from tv2_ports import abcd
A, Ops = tv2.A, tv2.Ops; p = json.load(open("results/tv2_r1d.json"))["tv"]; lay = json.load(open("results/layout_tv2_r1e.json")); Zl = np.array(lay["z"]); N = 8


def pieces(w):
    """the piece list of the bore (mouthpiece first) as tv2._bore builds it, and its end load"""
    got = []; run = Ops.run
    def rec(s, w): got.append(s); return run(s, w)
    Ops.run = rec
    try: z = tv2.evaluate(type("M", (), dict(w=w)), p)[0]
    finally: Ops.run = run
    return got[-1], z


def geometry(zs, collar, extra):
    """nodes in the seam plane: 8 bore runs, t1, c1; shape factors sum(ds / path) between them and to the outside"""
    body, air, rep = GEO; a = (air - C.seam_collar(air, zs)[0]) if collar else air; D = [q for q in a.slice(zs - .05).decompose() if q.area() > .3]; P = []
    for q in D:
        n = []
        for t in q.to_polygons(): t = np.array(t); u = np.roll(t, -1, 0); m = np.maximum(1, (np.hypot(*(u - t).T) / .15).astype(int)); n += [t[i] + (u[i] - t[i]) * k / m[i] for i in range(len(t)) for k in range(m[i])]
        P.append(np.array(n))
    xy, t1 = Zl[:2 * N].reshape(N, 2), np.array(lay["tubes_xy"][1]); c = np.array([x.mean(0) for x in P]); lab = []
    for i, q in enumerate(D):
        d = np.hypot(*(np.r_[xy, [t1]] - c[i]).T); k = int(np.argmin(d)); lab.append(k if d[k] < 1.5 and q.area() > 40 and abs(q.area() - 353) > 90 or (k < 8 and d[k] < .8) else 9)
    S = np.zeros((11, 11))      # 0-7 runs, 8 t1, 9 c1, 10 outside
    for i, a in enumerate(P):
        ds = np.hypot(*(np.roll(a, -1, 0) - a).T); L = [np.hypot(*(a[:, None] - b[None]).transpose(2, 0, 1)).min(1) if j != i else np.full(len(a), 99.) for j, b in enumerate(P)] + [C.RO - np.hypot(*a.T)]; L = np.array(L); k = L.argmin(0); l = L.min(0)
        for kk in range(len(P) + 1):
            m = (k == kk) & (l < 6); t = 10 if kk == len(P) else lab[kk]
            if lab[i] != t: v = (ds[m] / (l[m] + extra)).sum() * (1. if t == 10 else .5); S[lab[i], t] += v; S[t, lab[i]] += v
    area = {lab[i]: D[i].area() for i in range(len(D)) if lab[i] < 9}; return S, area


GEO = None


def cross(zs):
    """distance along the bore of each crossing of the plane z = zs"""
    t = np.linspace(0, 1 - 1e-9, 40001); P, L = Q.path(Zl, N, t); k = np.nonzero(np.diff(np.sign(P[:, 2] - zs)))[0]; s = t[k] * p["L_mm"]; return s if len(s) == N else np.r_[1.5, s]


def Zin(w, zs, S, g, necks=None):
    o, z0 = pieces(w); r, l, sh, sr, m = (np.array(x, float) for x in (o.r, o.l, o.sh, o.sr, o.m)); nm = 1 + 6 + 1 + 60; pos = np.r_[0, np.cumsum(l)]; s0 = pos[nm]; sc = np.sort(cross(zs)) * 1e-3 + s0
    cuts = list(sc) + ([x + d for x in sc for d in (-.0025, .0025)] if necks else []); R = []
    for i in range(len(r)):
        c = sorted(x for x in cuts if pos[i] < x < pos[i + 1]) if l[i] > 0 else []; e = [pos[i]] + c + [pos[i + 1]]
        for a, b in zip(e[:-1], e[1:]):
            q = r[i]; mid = (a + b) / 2
            if necks and l[i] > 0:
                k = int(np.argmin(abs(sc - mid)))
                if abs(sc[k] - mid) < .0025: q = q * np.sqrt(necks[k])
            R.append((q, b - a, int(sh[i]) if a == pos[i] else -1, sr[i] if a == pos[i] else 0., m[i], mid))
    Y = np.array(o.Y, complex); run = lambda X: tv2._chain(w, np.array([x[0] for x in X]), np.array([x[1] for x in X]), np.array([x[2] for x in X]), Y, np.array([x[3] for x in X]), np.array([x[4] for x in X]), A.RHO, A.C, A.ETA)
    ed = np.r_[-1, sc, 99]; seg = [[x for x in R if ed[k] <= x[5] < ed[k + 1]] for k in range(N + 1)]; T = [run(X) for X in seg]
    mul = lambda a, b: np.array([a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]])
    (d1, l1), (d2, l2) = tv2.tubes(p)[0]; res = lambda t: sum(tv2.K_PL) * A.RHO * tv2.C8.FLOW / (np.pi * t * t) ** 2; top = lay["tubes_ext"][1][1]; a1 = (top - zs) / (top - lay["tubes_ext"][1][0])
    T[N] = mul(mul(T[N], abcd(p["c0_port"], w, A.RHO, A.C)), Ops().cyl(d1 * 5e-4, l1 * a1 * 1e-3).run(w)); T.append(Ops().cyl(d1 * 5e-4, l1 * (1 - a1) * 1e-3).series(res(d1 * 5e-4)).run(w)); t = d2 * 5e-4
    E2 = mul(abcd(p["c1_port"], w, A.RHO, A.C), Ops().cyl(t, l2 * 1e-3 + .55 * t).series(res(t)).run(w)); zr = A.z_rad(w, t); YL = (E2[2] * zr + E2[3]) / (E2[0] * zr + E2[1])
    n = 11; Ym = np.zeros((len(w), n, n), complex)       # node 0 mouthpiece, 1..8 runs, 9 t1, 10 c1
    for k, X in enumerate(T): a, b, c, d = X; Ym[:, k, k] += d / b; Ym[:, k + 1, k + 1] += a / b; Ym[:, k, k + 1] -= 1 / b; Ym[:, k + 1, k] -= 1 / b
    Ym[:, 10, 10] += YL
    if g > 0:
        gm = g * 1e-3; y1 = 1 / (12 * A.ETA / gm ** 3 + 1j * w * 1.2 * A.RHO / gm)          # per unit shape factor
        order = np.argsort(np.argsort(cross(zs)))
        for i in range(10):
            Ym[:, i + 1, i + 1] += S[i, 10] * y1
            for j in range(i): y = S[i, j] * y1; Ym[:, i + 1, i + 1] += y; Ym[:, j + 1, j + 1] += y; Ym[:, i + 1, j + 1] -= y; Ym[:, j + 1, i + 1] -= y
    b = np.zeros((len(w), n, 1), complex); b[:, 0] = 1.; return np.linalg.solve(Ym, b)[:, 0, 0], z0


if __name__ == "__main__":
    GEO = C.build(p, dict(lay, seam=None)); So, _ = geometry(143.2, False, 0.); Sf, an = geometry(138.5, True, 0.); St = geometry(138.5, True, 2 * C.TH)[0]; a0 = geometry(138.5, False, 0.)[1]; nk = [min(1., an[k] / a0[k]) for k in range(8)]; print("necks, area ratio per run", np.round(nk, 3)); print("shape factor to the outside: old", So[:, 10].round(0), "new", St[:, 10].round(0)); print("between passages: old", round(So[:10, :10].sum() / 2), "new", round(St[:10, :10].sum() / 2))
    w = np.array(E.S.T.M.w); z, z0 = Zin(w, 143.2, So, 0.); print("check, no leak against tv2.evaluate: max rel. diff", float(abs(z / z0 - 1).max()))
    cases = {"no seam (r1d)": (143.2, So, 0., None), "new seam, glued": (138.5, St, 0., nk)}
    for g in (.02, .05, .1): cases[f"old flat seam, gap {g} mm"] = (143.2, So, g, None); cases[f"new seam, gap {g} mm"] = (138.5, St, g, nk)
    out = {}; tags = []; pk0 = None
    for i, (n, c) in enumerate(cases.items()):
        pk, h = E.S.T.peaks(Zin(w, *c)[0]); pk0 = (pk, h) if pk0 is None else pk0; out[n] = dict(res_cents=(1200 * np.log2(pk / pk0[0])).round(1).tolist(), dh=(h - pk0[1]).round(2).tolist())
        for j, cc in enumerate((-1., 2.5, 6.)): f = FR._F / 2 ** (cc / 1200); f = np.where(f > 0, f, f[f > 0].min()); FR.L._Z[f"{i}_{j}"] = np.fft.irfft(Zin(2 * np.pi * f, *c)[0], FR.L.NFFT)[: FR.L.NFFT // 2]
    from multiprocessing import Pool
    with Pool(4) as P: R = P.map(FR._onset2, [(f"{i}_{j}", n) for i in range(len(cases)) for j in range(3) for n in SC.IX], chunksize=2)
    for i, n in enumerate(cases): out[n]["sound"] = [round(float(np.mean([len(cs) for t, q, cs in R if q == k and t.split("_")[0] == str(i)])), 1) for k in SC.IX]; print(f"{n:28s}", out[n], flush=True)
    json.dump(dict(necks=nk, cases=out), open("results/seam_leak.json", "w"), indent=1)
