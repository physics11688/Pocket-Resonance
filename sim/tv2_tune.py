"""Final tuning on a real layout (computed): chambers as 3D two-ports of the printable solid (tv2_ports.py), as-built bends,
least squares on the bore radii, length, branch and small tube changes, then the layout is re-solved from the old one.
Usage: python3 tv2_tune.py <design.json> <layout.json> <out prefix> <rounds> <seconds per round>
Writes <prefix>.json (design with ports), <prefix>_layout.json (matching layout)."""
import os, sys, json, time, importlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
FIX = ("c0_port", "c1_port", "bends")


def score(m, LO):
    c, h = np.array(m["cents"], float), np.array(m["dh"], float); h[-1] = min(0, h[-1]) + max(0, h[-1] - 2.5)
    if not np.all(np.isfinite(c)): return 99.
    return .15 * np.abs(c).sum() + np.abs(h).sum() + .5 * max(0, np.abs(h).max() - .6) + 60 * max(0, m["dc"] - 1.095) + .3 * max(0, m["loud"] - LO)


def job(a):
    src, H, LO, seed, tmax = a; os.environ.update(NT="2", NBR="1", RUNS=str(int(src["runs"])), DC=os.environ.get("DC", "1.09")); t0 = time.time(); rng = np.random.default_rng(seed); best = []
    from scipy.optimize import least_squares
    import tv2, tv2_ls as S
    cur = dict(src)
    while time.time() - t0 < tmax:
        env = dict(LOUD=LO, WPK=rng.choice([3, 4, 6, 8]), WPH=rng.choice([.7, 1, 1.5, 2]), WEX=rng.choice([.2, .3, .4, .5]), WHF=rng.choice([.2, .4, .7]), WS=rng.choice([.1, .3, .6]), SIG=rng.choice([.003, .01, .03]), NPT=19, OCC=200, C6UP=rng.choice([0, 1, 2]))
        os.environ.update({k: str(v) for k, v in env.items()}); tv2.H_OUT = H; importlib.reload(S); fx = {k: src[k] for k in FIX if k in src}
        for i, k in enumerate(S.K):
            w = dict(t1_d=.4, t2_d=.4, t1_L=5., t2_L=5., b0L=12., b0d=1., b0x=.02, L_mm=10.).get(k, .01 if k.endswith("_cc") else 0)
            if w: S.LO[i], S.HI[i] = src[k] - w, src[k] + w
        if "b0x" in S.K: i = S.K.index("b0x"); S.LO[i] = max(S.LO[i], .868); S.HI[i] = max(S.HI[i], S.LO[i] + .01)
        d0 = S.dec; S.dec = lambda x: dict(d0(x), **fx)
        try: r = least_squares(S.res, S.start(int(rng.integers(1, 1 << 30)), cur), bounds=(0, 1), diff_step=1e-4, max_nfev=20, x_scale="jac")
        except ValueError: continue
        p = S.dec(r.x); m = {k: float(v) for k, v in S.res(r.x, True).items()}; pk, hh = S.T.peaks(tv2.evaluate(S.T.M, p)[0]); m.update(cents=np.round(1200 * np.log2(pk / S.T.PT), 1).tolist(), dh=np.round(hh - S.T.HT, 2).tolist())
        best.append((score(m, LO), m, p)); best.sort(key=lambda b: b[0]); best = best[:3]; cur = best[0][2]
    return best


def relay(a):
    """re-solve the layout for changed radii, warm start"""
    p, lay, seed, H = a; import tv2_layout_full as F; from scipy.optimize import minimize
    s = F.Prob(p); z = np.r_[np.array(lay["z"]), np.array(lay["tubes_xy"]).ravel()]; rng = np.random.default_rng(seed); z = z + rng.normal(0, .25 * (seed > 0), len(z))
    for mu, it in ((3, 60), (100, 200), (300, 80)): s.setup(z); z = minimize(s.f, z, args=(mu,), jac=True, method="L-BFGS-B", options=dict(maxiter=it)).x
    t = s.terms(z); nz = s.nz; return min(v for k, v in t.items() if k != "dL"), t, dict(z=z[:nz].tolist(), tubes_xy=z[nz:].reshape(3, 2).tolist(), tubes_ext=[list(map(float, e)) for e in s.ext], margins=t)


if __name__ == "__main__":
    dn, ln, out, rounds, sec = sys.argv[1:6]; import tv2, tv2_ports as TP, tv2_bend_fem as BF; d = json.load(open(dn if os.path.exists(dn) else os.path.join(tv2.HERE, "results", dn))); p, lay = d["tv"], json.load(open(ln)); LO = float(os.environ.get("LOUD", -16)); H = tv2.H_OUT
    for it in range(int(rounds) + 1):
        t = time.time(); base = {k: v for k, v in p.items() if k not in FIX}; q, rep = TP.ports(base, lay, 1.25); q["bends"] = [list(map(float, b)) for b in BF.spans(np.array(lay["z"]), int(p["runs"]))]; q["c0_cc"], q["c1_cc"] = map(float, rep["chambers_cc"])
        import tv2_asbuilt as AB; m = AB.metrics(q); print(f"round {it} as built: cents {m['cents']} dh {m['dh']} ratio {m['ratio']} loud {m['loud']}  c {rep['chambers_cc']}/{rep['model_cc']}  {time.time()-t:.0f}s", flush=True)
        json.dump(dict(model="tv2", status="computed; chambers as 3D two-ports of the solid, as-built bends", tv=q, m=m), open(out + ".json", "w"), indent=1); json.dump(lay, open(out + "_layout.json", "w"))
        if it == int(rounds): break
        with Pool(4) as P: B = sorted(sum(P.map(job, [(q, H, LO, 100 * it + k, float(sec)) for k in range(4)], chunksize=1), []), key=lambda b: b[0])
        for b in B[:4]:
            print(f"  score {b[0]:.2f} dc {b[1]['dc']:.3f} loud {b[1]['loud']:.1f} c {b[1]['cents']} dh {b[1]['dh']}", flush=True)
        for b in B[:4]:
            with Pool(4) as P: R = max(P.map(relay, [(b[2], lay, k, H) for k in range(4)], chunksize=1), key=lambda r: r[0])
            print(f"  layout margin {R[0]:.2f} dL {R[1]['dL']:.2f}", flush=True)
            if R[0] > -.12 and abs(R[1]["dL"]) < 1: p, lay = b[2], R[2]; break
        else: print("  no layout; keep the previous one"); break
