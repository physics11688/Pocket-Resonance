"""Final tuning on a real layout (computed): chambers as 3D two-ports of the printable solid (tv2_ports.py), as-built bends,
least squares on the bore radii, length, branch and small tube changes, then the layout is re-solved from the old one.
Usage: python3 tv2_tune.py <design.json> <layout.json> <out prefix> <rounds> <seconds per round>
Writes <prefix>_r<k>.json (design with ports, as built) and <prefix>_r<k>_layout.json for every round."""
import os, sys, json, time, importlib
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
os.environ.setdefault("WYC", "0.3"); os.environ.setdefault("WT2", "0"); os.environ.setdefault("WBR", "0")
FIX = ("c0_port", "c1_port", "bends", "c1_loss")


POLISH = float(os.environ.get("POLISH", 0))     # > 0: keep the layout, radii may move by this many mm


def score(m, LO):
    c, h = np.array(m["cents"], float), np.array(m["dh"], float); h[-1] = min(0, h[-1]) + max(0, h[-1] - 4.); h[0] = min(0, h[0]) + max(0, h[0] - 2.)
    if not np.all(np.isfinite(c)): return 99.
    return .15 * np.abs(c).sum() + np.abs(h).sum() + .5 * max(0, np.abs(h).max() - .6) + 60 * max(0, m["dc"] - 1.095) + .3 * max(0, m["loud"] - LO)


def job(a):
    src, H, LO, seed, tmax = a; os.environ.update(NT="2", NBR="1", RUNS=str(int(src["runs"])), DC=os.environ.get("DC", "1.09")); t0 = time.time(); rng = np.random.default_rng(seed); best = []
    from scipy.optimize import least_squares
    import tv2, tv2_ls as S
    cur = dict(src); tv2.H_OUT = H; OCC0 = tv2.occupancy(src) + float(os.environ.get('DOCC', 0))
    while time.time() - t0 < tmax:
        env = dict(LOUD=LO, WPK=rng.choice([3, 4, 6, 8]), WPH=rng.choice([.7, 1, 1.5, 2]), WEX=rng.choice([.2, .3, .4, .5]), WHF=rng.choice([.2, .4, .7]), WS=rng.choice([.1, .3, .6]), SIG=rng.choice([.003, .01, .03]), NPT=19, OCC=OCC0, WO=.3, C6UP=rng.choice([0, 1, 2, 4]), C4UP=rng.choice([0, 1, 2, 3]), E5UP=rng.choice([0, 0, 1, 2]), WC4=rng.choice([1, 2, 3]), WLO=rng.choice([.35, 1.]), WD=200)
        os.environ.update({k: str(v) for k, v in env.items()}); tv2.H_OUT = H; importlib.reload(S); fx = {k: src[k] for k in FIX if k in src}
        for i, k in enumerate(S.K):
            w = dict(t1_d=.4, t2_d=.4, t1_L=5., t2_L=5., b0L=12., b0d=1., b0x=.02, L_mm=10.).get(k, .01 if k.endswith("_cc") else 0)
            if POLISH: w = .0004 if k == "b0x" else .01 if k == "L_mm" or k.endswith("_cc") else POLISH if k[0] == "a" else dict(t1_d=.2, t2_d=.2, t1_L=1.5, t2_L=2.5, b0L=.5, b0d=.4).get(k, 0)
            if w: S.LO[i], S.HI[i] = src[k] - w, src[k] + w
        if "b0x" in S.K and not POLISH: i = S.K.index("b0x"); S.LO[i] = max(S.LO[i], .868); S.HI[i] = max(S.HI[i], S.LO[i] + .01)
        d0 = S.dec; S.dec = lambda x: dict(d0(x), **fx)
        try: r = least_squares(S.res, S.start(int(rng.integers(1, 1 << 30)), cur), bounds=(0, 1), diff_step=1e-4, max_nfev=20, x_scale="jac")
        except ValueError: continue
        p = S.dec(r.x); m = {k: float(v) for k, v in S.res(r.x, True).items()}; pk, hh = S.T.peaks(tv2.evaluate(S.T.M, p)[0]); m.update(cents=np.round(1200 * np.log2(pk / S.T.PT), 1).tolist(), dh=np.round(hh - S.T.HT, 2).tolist())
        best.append((score(m, LO), m, p)); best.sort(key=lambda b: b[0]); best = best[:4]; cur = (best[0] if rng.random() < .6 else best[rng.integers(len(best))])[2]
    return best


def relay(a):
    """re-solve the layout for changed radii, warm start"""
    p, lay, seed, H = a; import tv2_layout_full as F; from scipy.optimize import minimize
    s = F.Prob(p); z = np.r_[np.array(lay["z"]), np.array(lay["tubes_xy"]).ravel()]; rng = np.random.default_rng(seed); z = z + rng.normal(0, (0, .2, .5, 1.)[seed % 4], len(z))
    for mu, it in ((3, 60), (30, 150), (100, 250), (400, 150), (400, 100)): s.setup(z); z = minimize(s.f, z, args=(mu,), jac=True, method="L-BFGS-B", options=dict(maxiter=it)).x
    t = s.terms(z); nz = s.nz; return min(v for k, v in t.items() if k != "dL"), t, dict(z=z[:nz].tolist(), tubes_xy=z[nz:].reshape(3, 2).tolist(), tubes_ext=[list(map(float, e)) for e in s.ext], margins=t)


def judge(a):
    """as-built score of one layout"""
    p, lay, LO = a; import tv2_ports as TP, tv2_bend_fem as BF, tv2_asbuilt as AB
    try: q, rep = TP.ports(p, lay, .8)
    except Exception: return 99., None, None, None
    q["bends"] = [list(map(float, b)) for b in BF.spans(np.array(lay["z"]), int(p["runs"]))]; q["c0_cc"], q["c1_cc"] = map(float, rep["chambers_cc"]); m = AB.metrics(q); m["dc"] = max(m["ratio"]); return score(m, LO), q, m, rep


def same(p, lay):
    """the same layout with the tube sizes of p"""
    import tv2_layout_full as F, tv2_layout3d as Q; z = np.array(lay["z"]); foot = Q.path(z, int(p["runs"]), np.array([p["b0x"]]))[0][0]; s = F.Prob(p); zz = np.r_[z, np.array(lay["tubes_xy"]).ravel()]; s.setup(zz); t = s.terms(zz)
    return min(v for k, v in t.items() if k != "dL"), t, dict(lay, tubes_ext=[list(map(float, e)) for e in s.ext], margins=t)


def layouts(p, lay, H, LO, n=16, k=8):
    """warm re-solve from n perturbed starts; the feasible ones are judged as built; best (score, q, m, rep, lay) or None"""
    if POLISH: r = same(p, lay); print(f"  same layout, margin {r[0]:.2f}", {a: round(b, 2) for a, b in r[1].items()}, flush=True); return (*judge((p, r[2], LO)), r[2])
    with Pool(4) as P:
        R = P.map(relay, [(p, lay, s, H) for s in range(n)], chunksize=1); ok = sorted([r for r in R if r[0] > -.12 and abs(r[1]["dL"]) < 1], key=lambda r: -r[0])[:k]
        if not ok: print(f"  layout margin {max(r[0] for r in R):.2f}", flush=True); return None
        J = P.map(judge, [(p, r[2], LO) for r in ok], chunksize=1)
    i = int(np.argmin([j[0] for j in J])); print("  as built, all layouts:", sorted(round(j[0], 1) for j in J), flush=True); return (*J[i], ok[i][2])


if __name__ == "__main__":
    dn, ln, out, rounds, sec = sys.argv[1:6]; import tv2, tv2_ports as TP, tv2_bend_fem as BF; d = json.load(open(dn if os.path.exists(dn) else os.path.join(tv2.HERE, "results", dn))); p, lay = d["tv"], json.load(open(ln)); LO = float(os.environ.get("LOUD", -16)); H = tv2.H_OUT
    B = [(0, 0, {k: v for k, v in p.items() if k not in FIX})]
    for it in range(int(rounds) + 1):
        for b in B[:3]:
            t = time.time(); r = layouts({k: v for k, v in b[2].items() if k not in FIX}, lay, H, LO)
            if r is not None and r[0] < 90: break
        else: print("no layout"); break
        sc, q, m, rep, lay = r; print(f"round {it} as built: score {sc:.2f} cents {m['cents']} dh {m['dh']} ratio {m['ratio']} loud {m['loud']}  c {rep['chambers_cc']}/{rep['model_cc']}  mid speed {rep['c1_flow']['mid_speed']}  {time.time()-t:.0f}s", flush=True)
        json.dump(dict(model="tv2", status="computed; chambers as 3D two-ports of the solid, as-built bends", tv=q, m=m), open(out + f"_r{it}.json", "w"), indent=1); json.dump(lay, open(out + f"_r{it}_layout.json", "w"))
        if it == int(rounds): break
        with Pool(4) as P: B = sorted(sum(P.map(job, [(q, H, LO, int(time.time()) + k, float(sec)) for k in range(4)], chunksize=1), []), key=lambda b: b[0])
        import tv2_screen as SC
        keep = B[:int(os.environ.get("NSCR", 8))]; LP = SC.screen([b[2] for b in keep]); B = sorted(zip(keep, LP), key=lambda x: x[1]["short"] + .2 * x[1]["pit"] + .5 * max(0, x[0][1]["loud"] - LO) + 60 * max(0, x[0][1]["dc"] - 1.092))
        for b, l in B[:5]: print(f"  lip short {l['short']:.1f} pit {l['pit']:.1f} {l['sound']} c {l['cents']} | score {b[0]:.2f} dc {b[1]['dc']:.3f} loud {b[1]['loud']:.1f} c {b[1]['cents']} dh {b[1]['dh']}", flush=True)
        json.dump([dict(tv={k: v for k, v in b[2].items() if k not in FIX}, m=b[1], lip=l) for b, l in B], open(out + f"_cand{it}.json", "w"))
        B = [b for b, _ in B]
