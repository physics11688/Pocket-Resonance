"""tf_lip_check3 with a passive fit. The plain vector fit leaves the direct term (instant load on the lip) anywhere
between -300 and +2 Zc depending on the number of poles; that alone changes the played result or stops the solver.
Here, after TrumpetForge research/freeform-20261226/play.py: resonances below fm from a vector fit; the rest is a
non-negative combination (NNLS) of broad poles above fm and a resistance, the same recipe for every instrument, so the
load can never supply energy. Computed.
play <name> <fm Hz> | sum : each device against the trumpet, same fm, over all fm."""
import sys, os, json, glob, numpy as np
from scipy.optimize import nnls
import tf_lip_check3 as K
C = K.C; os.makedirs(C.OUT, exist_ok=True)
if sys.argv[1] == "play":
    n, fm = sys.argv[2], float(sys.argv[3]); f = np.arange(30., fm + 400, 2.); Z = K.z_of(n, f); s = 2j * np.pi * f; w = 1 / abs(Z)
    B = lambda p, c: c / (s - p) + np.conj(c) / (s - np.conj(p)); best = None
    for k in (50, 60, 70, 80):
        po, r, d, _ = C.T.vf(f, Z, k); fi = po.imag / 2 / np.pi; q = (fi > 20) & (fi < fm) & (-po.real < .3 * po.imag) & (r.real > 0)
        P, R = po[q], r[q]; hp = np.array([-a * v + 1j * v for v in 2 * np.pi * fm * np.array([1.03, 1.15, 1.4, 2, 3, 5]) for a in (.08, .3)] + [-2 * np.pi * 60 + 2j * np.pi * 5])
        g = f < fm; zr = (Z - sum(B(p, c) for p, c in zip(P, R))) * w; M = np.array([B(p, 1.) for p in hp] + [np.ones_like(s)]).T * w[:, None]; M, y = M[g], zr[g]
        sc = np.linalg.norm(M, axis=0); c = nnls(np.vstack([M.real, M.imag]) / sc, np.r_[y.real, y.imag])[0] / sc; P2, R2 = np.r_[P, hp], np.r_[R, c[:-1]]
        Zf = sum(B(p, v) for p, v in zip(P2, R2)) + c[-1]; e = dict(pairs=k, modes=int(q.sum()), err=float(np.sqrt(np.mean(abs((Zf - Z) / Z)[g] ** 2))), err_low=float(np.sqrt(np.mean(abs((Zf - Z) / Z)[f < 1500] ** 2))), d=float(c[-1] / C.ZC), load=float((c[-1] + 2 * R2.real.sum() / 96000) / C.ZC), min_re=float(Zf[g].real.min() / C.ZC))
        if e["min_re"] > 0 and (best is None or e["err"] < best[0]["err"]): best = (e, P2, R2, c[-1])
    e, P2, R2, d = best; tag = f"{n}_fm{fm:.0f}"; print(tag, e, flush=True); json.dump(e, open(os.path.join(C.OUT, tag + "_fit.json"), "w"))
    open(os.path.join(C.OUT, tag + ".modes"), "w").write("\n".join(["%r 0" % float(d)] + ["%r %r %r %r 0 0" % (float(q.real), float(q.imag), float(v.real), float(v.imag)) for q, v in zip(P2, R2)]) + "\n")
    if len(sys.argv) < 5:
        for l in "AB": np.savez_compressed(os.path.join(C.OUT, f"{tag}_{l}.npz"), **C.play(tag, l))
else:
    fits = {os.path.basename(p)[:-9]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(C.OUT, "*_fit.json")))}; out = dict(fits=fits, pairs=[])
    good = [n for n, e in fits.items() if os.path.exists(os.path.join(C.OUT, n + "_A.npz"))]; print("used", good)
    for l in "AB":
        R = {n: np.load(os.path.join(C.OUT, f"{n}_{l}.npz")) for n in good}
        for dev in sorted({n.rsplit("_", 1)[0] for n in good} - {"trumpet"}):
            res, cen = [], []
            for a in good:
                if not a.startswith("trumpet"): continue
                for b in good:
                    if a.split('_fm')[1] != b.split('_fm')[1] or b.rsplit("_", 1)[0] != dev or a == b: continue
                    t, r = R[a], R[b]; x, y = [], []
                    for k in range(7):
                        g, h = r["note"] == k, t["note"] == k; w = g & h & (r["P"] >= 1500) & (r["P"] <= 5000)
                        x.append(np.median(t["U"][w] / r["U"][w]) if w.sum() > 2 else np.nan); y.append(1200 * np.log2(np.median(r["f"][g]) / np.median(t["f"][h])) if g.any() and h.any() else np.nan)
                    res.append(x); cen.append(y)
            res, cen = map(np.array, (res, cen)); q = lambda v, d: [[round(float(z), d) for z in c] for c in (np.nanmin(v, 0), np.nanmedian(v, 0), np.nanmax(v, 0))]
            print(l, dev, len(res), "resist min/med/max", *q(res, 2), "cents", *q(cen, 0), sep="\n   "); out["pairs"].append(dict(lip=l, name=dev, n=len(res), resist=q(res, 3), cents=q(cen, 1)))
        for n in good:
            r = R[n]; row = dict(lip=l, name=n, settings=[int((r["note"] == k).sum()) for k in range(7)], pmin=[float(r["P"][r["note"] == k].min()) if (r["note"] == k).any() else None for k in range(7)])
            out.setdefault("reach", []).append(row); print(l, n, row["settings"], row["pmin"])
    json.dump(out, open(os.path.join(C.OUT, "fit_spread.json"), "w"), indent=1)
