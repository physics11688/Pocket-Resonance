"""Plan T search (tv.py): make the short branched bore's input impedance look
like the trumpet's from 150 Hz to FCMAX (default 1100 Hz, up to written C6),
partials 2..6 and 8 (the 7th is reference only, owner 2026-12-22), with the
static resistance in [DC_LO, DC_HI] x trumpet (incl. mouthpiece), loudness
<= LOUD_T dB(A) re trumpet and the packing volume <= VOL_T cc.
Stage "de": differential evolution over bore, branches, cavity (muffler fixed).
Stage "pw": Powell over everything incl. muffler and loudness.  Computed, 1D.
Usage: python3 tv_opt.py de <out.json> [seed]
       python3 tv_opt.py pw <out.json> <start.json>"""
import os, sys, json
import numpy as np
from scipy.optimize import differential_evolution, minimize
import tv
import opt_c07_quiet as Q7
import feel_robust as FR
_c = os.getcwd(); os.chdir(os.path.join(tv.HERE, "review")); import resistance_check as RC; os.chdir(_c)

FCMAX = float(os.environ.get("FCMAX", 1100)); F = np.arange(float(os.environ.get("FMIN", 150)), FCMAX, 1.0)
VOL_T = float(os.environ.get("VOL_T", 450)); LOUD_T = float(os.environ.get("LOUD_T", -37))
DC_LO, DC_HI = float(os.environ.get("DC_LO", 0.95)), float(os.environ.get("DC_HI", 1.035))
W_PK = float(os.environ.get("W_PK", 0.5)); W_CENT = float(os.environ.get("W_CENT", 0.3))
WARP = 2 ** (float(os.environ.get("WARP_C", 2.5)) / 1200)   # score at the +2.5 cent print/bend shift
M = Q7.E.Model(F / WARP, n=140); ZT = Q7.E.Model(F, n=140).zt
if os.environ.get("REF"):   # match a known-good DEVICE (e.g. tv_q5_es, which plays well in the lip model) instead of the trumpet
    ZT = tv.evaluate(M, json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", os.environ["REF"])))["tv"])[0]
LZT = 20 * np.log10(np.abs(ZT)); WC = np.sqrt(np.clip(np.abs(ZT) / np.median(np.abs(ZT)), .2, 20)); WC /= np.sqrt(np.mean(WC ** 2))
PARTS = [2, 3, 4, 5, 6, 8]
A_MIN = float(os.environ.get("A_MIN", 3.5)); A0_MIN = float(os.environ.get("A0_MIN", 3.5))   # bore radius floors (mm): constrictions cost resistance
A_MAX = float(os.environ.get("A_MAX", 99))
AMINS = [float(x) for x in os.environ["A_MINS"].split(",")] if os.environ.get("A_MINS") else [A0_MIN] + [A_MIN] * (tv.NA - 1)     # bore radius cap (mm): the widest tube sets the coil size
VOLMODE = os.environ.get("VOLMODE", "pack0")   # "pack": helix envelope of pack_tv.plan (best R/d in 1.5..2.5)
W_V = float(os.environ.get("W_V", 0.02)); W_DCP = float(os.environ.get("W_DCP", 200))   # per cc above VOL_T
W_PH = float(os.environ.get("W_PH", 0.0)); W_PKMAX = float(os.environ.get("W_PKMAX", 0.0))
W_LOW = float(os.environ.get("W_LOW", 0.0))   # per dB of peak height below the trumpet (weak partials lose to stronger ones)
W_EXC = float(os.environ.get("W_EXC", 0.0))
W_RES = float(os.environ.get("W_RES", 1.0))   # weight of the whole resonance-match part

B = dict(L_mm=(float(os.environ.get("L_LO", 220)), float(os.environ.get("L_HI", 480))), **{f"a{i}": (AMINS[i], min(9.0 if i < tv.NA - 1 else 16.0, A_MAX)) for i in range(tv.NA)},
         **{k: v for i in range(tv.NB) for k, v in ((f"b{i}x", (.02, .98)), (f"b{i}L", (5, 400)), (f"b{i}d", (3, 14)))},
         box_d_mm=(float(os.environ.get("BOXD_LO", 36)), 64), box_L_mm=(5, 90), **{f"r{i+1}": (.03, 6) for i in range(tv.NS)},
         vent_d_mm=(float(os.environ.get("VENT_LO", 4)), 20), vent_L_mm=(5, 80), muff_cc=(10, 200), conn_d_mm=(float(os.environ.get("VENT_LO", 4)), 20), conn_L_mm=(5, 80),
         muff2_cc=(10, 200), out_d_mm=(float(os.environ.get("VENT_LO", 4)), 20), out_L_mm=(5, 120))
MUFF = ["vent_d_mm", "vent_L_mm", "muff_cc", "conn_d_mm", "conn_L_mm", "muff2_cc", "out_d_mm", "out_L_mm"]


def peaks(z):
    a = np.log(np.abs(z)); fq, hh = [], []
    for i in PARTS:
        idx = np.where((F > 116.5 * i * .92) & (F < 116.5 * i * 1.08))[0]; j = idx[np.argmax(a[idx])]
        if j in (idx[0], idx[-1]): fq.append(np.nan); hh.append(a[j]); continue
        y0, y1, y2 = a[j - 1:j + 2]; den = y0 - 2 * y1 + y2; dj = float(np.clip(.5 * (y0 - y2) / den, -.5, .5)) if den < 0 else 0.
        fq.append(F[j] + dj); hh.append(y1 - .25 * (y0 - y2) * dj)
    return np.array(fq), np.array(hh) * 20 / np.log(10)


PT, HT = peaks(ZT)
QS = np.arange(1, 6) * 1e-4; DCT = np.array([RC.mp(q) + RC.trumpet(q) for q in QS])


def vol_of(p):
    if VOLMODE == "bottle":                       # helix inside a 66 mm cylinder: envelope of the needed height
        import pack_tv
        return pack_tv.plan_bottle(p, 66.0)["envelope_raw"]   # unrounded: smooth for gradient methods
    if VOLMODE == "tight":                        # custom-cell bundle, 5 runs (pack_tv.plan_tight)
        import pack_tv
        return float(pack_tv.plan_tight(p, max(tv.BUNDLE_N, 5))["envelope_cc"])
    if VOLMODE == "bundle":                       # straight-run bundle with tv.BUNDLE_N runs (pack_tv --bundle)
        import pack_tv
        return float(pack_tv.plan_bundle(p, p["L_mm"] / max(tv.BUNDLE_N, 1) + 0.01)["envelope_cc"])
    if VOLMODE != "pack":
        return tv.volume_cc(p)
    import pack_tv
    idm = 2 * max(p[f"a{i}"] for i in range(tv.NA))
    return float(min(pack_tv.plan(p, r)["envelope_cc"] for r in np.linspace(1.5 * idm, 2.5 * idm, 5)))


def dc_ratio(p):
    return float(max((RC.mp(q) + tv.dc_bore(p, q) + tv.dc_vent(p, q)) / t for q, t in zip(QS, DCT)))


class _W:
    def __init__(self, f): self.f = f; self.w = 2 * np.pi * f


_LF = FR.LP.freqs(); _LM = Q7.E.Model(_LF); _IDX = []
for _h in FR.LP.table():
    if _h["pm"] in (3000., 5000.):
        _sp = FR.LP.SPREAD[::int(os.environ.get("LOUD_STEP", 1))]
        _H = np.array(_h["harmonics"]); _fk = _H[:, 0][:, None] * (1 + _sp)[None, :]
        _IDX += list(np.searchsorted(_LF, _fk.ravel()).clip(0, len(_LF) - 1))
_IDX = np.unique(_IDX); _LW = _W(_LF[_IDX])


def fast_loud(p):
    """same number as feel_robust.static's loudness, evaluated only at the
    frequencies loud_proxy reads (checked equal on the start design)."""
    g = np.zeros(len(_LF)); g[_IDX] = tv.evaluate(_LW, p)[1]
    return max(max(FR.LP.rel_dBA(_LF, g, _LM.gt, pm=3000.)), max(FR.LP.rel_dBA(_LF, g, _LM.gt, pm=5000.)))


def metrics(p, loud=False):
    z = tv.evaluate(M, p)[0]
    lz = 20 * np.log10(np.abs(z)); curve = float(np.sqrt(np.mean((WC * (lz - LZT)) ** 2)))
    exc = float(np.sqrt(np.mean(np.maximum(0, lz - LZT - 3) ** 2)))   # device above trumpet by >3 dB (spurious peaks)
    pk, hh = peaks(z); cents = 1200 * np.log2(pk / PT); dh = hh - HT
    ph = np.degrees(np.angle(z / ZT)); sg = []
    for c in PT:   # |Z|-weighted signed phase difference within +-3 % of each matched partial
        b = (F > c * .97) & (F < c * 1.03); wb = np.abs(ZT[b]); sg.append(float(np.sum(wb * ph[b]) / np.sum(wb)))
    out = dict(curve=curve, exc=exc, cents=cents, dh=dh, ph=np.array(sg), dc=dc_ratio(p), vol=vol_of(p))
    if loud: out["loud"] = fast_loud(p)
    return out


def J(p, loud=False):
    m = metrics(p, loud); ce = np.nan_to_num(m["cents"], nan=300.)
    j = W_RES * (m["curve"] + W_CENT * float(np.sqrt(np.mean(ce ** 2))) + W_PK * float(np.sqrt(np.mean(m["dh"] ** 2))) + W_PKMAX * float(np.max(np.abs(m["dh"])))
                 + W_PH * float(np.sqrt(np.mean(m["ph"] ** 2))) + W_EXC * m["exc"]
                 + W_LOW * float(np.sum(np.maximum(0, -m["dh"] - 0.5))))
    j += W_DCP * max(0, m["dc"] - DC_HI) + 50 * max(0, DC_LO - m["dc"]) + W_V * max(0, m["vol"] - VOL_T)
    if loud: j += 3 * max(0, m["loud"] - LOUD_T)
    return j, m


DE_FULL = os.environ.get("DE_FULL", "0") == "1"
DE_KEYS = list(B) if DE_FULL else [k for k in B if k not in MUFF]


def de_f(x):
    p = dict(tv.DEFAULT); p.update(zip(DE_KEYS, x)); return J(p, DE_FULL)[0]


def show(tag, p, m):
    print(f"{tag} curve {m['curve']:.2f} dB exc {m['exc']:.2f} cents {np.round(m['cents'], 0)} dh {np.round(m['dh'], 1)} ph {np.round(m['ph'], 1)} dc {m['dc']:.3f} vol {m['vol']:.0f} cc"
          + (f" loud {m['loud']:.1f}" if "loud" in m else ""), flush=True)


def save(out, p, stage):
    json.dump(dict(model="tv", tv={k: float(v) for k, v in p.items()}, nb=tv.NB,
                   status=f"computed: tv_opt.py {stage} (1D, plan T)"), open(out, "w"), indent=1)


if __name__ == "__main__":
    stage, out = sys.argv[1], sys.argv[2]
    if stage == "de":
        keys = DE_KEYS; base = dict(tv.DEFAULT); f = de_f
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        best = [1e9]
        def cb(xk, convergence=None):
            p = dict(base); p.update(zip(keys, xk)); v, m = J(p, DE_FULL)
            if v < best[0] - 1e-3:
                best[0] = v; show(f"J {v:.3f}", p, m); save(out, p, "de")
        r = differential_evolution(f, [B[k] for k in keys], seed=seed, maxiter=int(os.environ.get("GENS", 300)), popsize=12,
                                   tol=1e-7, polish=False, workers=int(os.environ.get("WORKERS", 2)), updating="deferred", callback=cb)
        cb(r.x)
    else:
        p0 = dict(tv.DEFAULT); p0.update(json.load(open(sys.argv[3]))["tv"])
        keys = os.environ.get("FREE", ",".join(B)).split(",")
        lo = np.array([B[k][0] for k in keys]); hi = np.array([B[k][1] for k in keys])
        to_p = lambda x: {**p0, **dict(zip(keys, lo + (hi - lo) / (1 + np.exp(-x))))}
        u = np.clip((np.array([p0[k] for k in keys]) - lo) / (hi - lo), 1e-3, 1 - 1e-3); x0 = np.log(u / (1 - u))
        best = [1e9]
        def cb(x):
            p = to_p(x); v, m = J(p, True)
            if v < best[0] - 1e-4:
                best[0] = v; show(f"J {v:.3f}", p, m); save(out, p, "pw")
        cb(x0)
        r = minimize(lambda x: J(to_p(x), True)[0], x0, method="Powell", callback=cb,
                     options=dict(maxiter=int(os.environ.get("ITERS", 3)), xtol=1e-2, ftol=1e-4))
        cb(r.x)
