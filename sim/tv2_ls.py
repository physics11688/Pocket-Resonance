"""Bounded least-squares design search for tv2.py (computed, 1D).
Residuals: complex log(Z_device / Z_trumpet), weighted towards the peaks, 60-2000 Hz, plus hinge residuals for
static loss (DC), occupancy (OCC), bore length that fits the 7-run layout, loudness (LOUD) and smooth radii.
Gauss-Newton needs smooth residuals: no peak picking here (that is what stopped Powell/L-BFGS before).
Usage: DC=1.09 OCC=0 LOUD=-14 RUNS=7 NPT=13 NBR=2 VENT=0|1 python3 tv2_ls.py <seed0> <nseeds> <out.jsonl> [start.json]"""
import os, sys, json, time
import numpy as np
from scipy.optimize import least_squares
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tv, tv2, opt_c07_quiet as Q7, feel_robust as FR
E = lambda k, d: float(os.environ.get(k, d))
DC, OCC, LOUD, RUNS, NPT, NBR, VENT = E("DC", 1.09), E("OCC", -5), E("LOUD", -14), int(E("RUNS", 7)), int(E("NPT", 13)), int(E("NBR", 2)), int(E("VENT", 0))
WD, WO, WS, WPH = E("WD", 60), E("WO", .05), E("WS", .15), E("WPH", 1.)
F = np.arange(60., 2000., 4.); WARP = 2 ** (E("WARPC", 2.5) / 1200)
M = Q7.E.Model(F / WARP, n=140); ZT = Q7.E.Model(F, n=140).zt * 10 ** ((E("C6UP", 0) * np.exp(-((F - 908) / 45) ** 2) + E("C4UP", 0) * np.exp(-((F - 233) / 25) ** 2) + E("E5UP", 0) * np.exp(-((F - 584) / 30) ** 2)) / 20)   # C6UP: ask for a taller 8th-partial peak (dB)
NOSCR = int(E("NOSCR", 0))     # 1: no screens, box = plain 1 cc junction
W = np.clip(np.abs(ZT) / np.median(np.abs(ZT)), .15, 12) ** E("WEX", .5); W *= np.where(F < 190, E("WLO", .35), 1) * np.where(F > 1100, E("WHF", .6), 1); W /= np.sqrt(np.mean(W ** 2))
PEAK = np.array([233, 350, 466, 587, 699, 932.]); W = np.where(abs(F - 233) < 60, W * E("WC4", 1), W)
for c in PEAK: W = np.where(abs(F - c) < .035 * c, W * E("WPK", 1.5), W)
import tv_opt as T

B = dict(L_mm=(850, 1400), box_d_mm=(12, 40), box_L_mm=(8, 60), r1=(.02, 6), r2=(.02, 6), r3=(.02, 6), vent_d_mm=(8, 20), vent_L_mm=(5, 60),
         muff_cc=(4, 80), conn_d_mm=(8, 20), conn_L_mm=(5, 80), muff2_cc=(15, 140), out_d_mm=(8, 20), out_L_mm=(5, 120))
A0 = (3.6, 6.5); AR = (E("AMIN", 4.2), E("AMAX", 9.5))


NT = int(E("NT", 0))            # >0: plain-tube exhaust with NT tubes (no screens, no diffusers)
TB = dict(c0_cc=(E("C0MIN", 2), E("C0MAX", 90)))
for _i in range(1, NT + 1): TB.update({f"t{_i}_d": (8, E("TDMAX", 22)), f"t{_i}_L": (4, 140) if _i > 1 else (E("T1MIN", 4), E("T1MAX", 140))}); TB.update({f"c{_i}_cc": (8, E("C1MAX", 160))} if _i < NT else {})


def keys_bounds():
    b = dict(L_mm=B["L_mm"], **TB) if NT else dict(B); b.update({f"a{i}": (A0 if i == 0 else AR) for i in range(NPT)})
    for j in range(NBR): b.update({f"b{j}x": (E("BXLO", .05), .985), f"b{j}L": (15, 330), f"b{j}d": (3., 9.)})
    if VENT: b["vx"] = (.45, .99)
    return b


BB = keys_bounds(); K = list(BB); LO = np.array([BB[k][0] for k in K]); HI = np.array([BB[k][1] for k in K]); LOGK = np.array([k in ("r1", "r2", "r3") for k in K])
def dec(x):
    v = LO + (HI - LO) * x; v = np.where(LOGK, LO * (HI / LO) ** x, v); p = dict(zip(K, map(float, v)), runs=RUNS)
    if NOSCR and not NT: p.update(box_d_mm=14., box_L_mm=6.5, r1=0., r2=0., r3=0.)
    return p
def enc(p):
    v = np.clip(np.array([p[k] for k in K], float), LO, HI); x = (v - LO) / (HI - LO); x[LOGK] = (np.log(np.maximum(v, 1e-9) / LO) / np.log(HI / LO))[LOGK]; return np.clip(x, .003, .997)


def res(x, full=False):
    p = dec(x); z, _ = tv2.evaluate(M, p); l = np.log(z / ZT); l = l.real + 1j * np.angle(np.exp(1j * l.imag)) * WPH
    r = W * 8.686 * l / np.sqrt(2 * len(F)) ; a = tv2.radii(p)
    dcr, occ, need = tv2.dc_ratio(p), tv2.occupancy(p), tv2.run_need(p); g = np.zeros(len(T._LF)); g[T._IDX] = tv2.evaluate(T._LW, p)[1]
    ld = max(max(FR.LP.rel_dBA(T._LF, g, T._LM.gt, pm=q)) for q in (3000., 5000.))
    if full: return dict(fit=float(np.sqrt(np.sum(np.abs(r) ** 2))), dc=dcr, occ=occ, need=need, loud=ld)
    return np.r_[r.real, r.imag, WD * max(0, dcr - DC), WO * max(0, occ - OCC), .1 * max(0, -need), .5 * max(0, ld - LOUD), WS * np.diff(a, 2) * (NPT - 1) ** .5 / 3]


def start(seed, src):
    rng = np.random.default_rng(seed); p = {k: float(LO[i] + (HI - LO)[i] * rng.uniform(.1, .6)) for i, k in enumerate(K)}
    src = dict(src); a = tv2.radii(src); an = np.interp(np.linspace(0, 1, NPT), np.linspace(0, 1, len(a)), a); p.update({f"a{i}": v for i, v in enumerate(an)})
    p.update({k: src[k] for k in src if k in p and not k[0] == "a"}); p["L_mm"] = src["L_mm"]
    for j in range(tv._nb(src), NBR): p[f"b{j}d"] = 3.2; p[f"b{j}L"] = float(rng.uniform(20, 200))
    if VENT: p["vx"] = float(rng.uniform(.6, .97))
    x = enc(p); return np.clip(x + rng.normal(0, .0 if seed == 0 else E("SIG", .08), len(x)), .003, .997)


if __name__ == "__main__":
    s0, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    src = json.load(open(os.path.join(HERE, "results", sys.argv[4] if len(sys.argv) > 4 else "tv_q5_es.json")))["tv"]
    for s in range(s0, s0 + n):
        t = time.time(); r = least_squares(res, start(s, src), bounds=(0, 1), diff_step=1e-4, max_nfev=int(E("NFEV", 40)), x_scale="jac", method="trf")
        p = dec(r.x); m = res(r.x, True); z = tv2.evaluate(T.M, p)[0]; pk, hh = T.peaks(z); m.update(cost=float(r.cost), cents=np.round(1200 * np.log2(pk / T.PT), 1).tolist(), dh=np.round(hh - T.HT, 2).tolist())
        with open(out, "a") as f: f.write(json.dumps(dict(seed=s, cfg=dict(DC=DC, OCC=OCC, LOUD=LOUD, RUNS=RUNS, NPT=NPT, NBR=NBR, VENT=VENT, H_OUT=tv2.H_OUT, NOSCR=NOSCR, NT=NT, C6UP=E("C6UP", 0), **{k: E(k, 0) for k in ("WPK", "WPH", "WEX", "WHF", "WLO")}), m=m, tv=p)) + "\n")
        print(f"s{s} cost {r.cost:.2f} fit {m['fit']:.2f} dc {m['dc']:.3f} occ {m['occ']:.0f} need {m['need']:.0f} loud {m['loud']:.1f} c {m['cents']} dh {m['dh']} {time.time()-t:.0f}s", flush=True)
