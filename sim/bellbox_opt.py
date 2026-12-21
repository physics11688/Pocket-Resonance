"""Plan A search: screens, box, vent muffler, mouth and tuning of bellbox.py so
that the input impedance matches the trumpet (peak_match MODE=curve error +
peak cents) with loudness <= LOUD_T and resistance <= DC_T, small box preferred.
Powell on bounded/log parameters.  Computed, 1D.
Usage: python3 bellbox_opt.py <out.json> [start.json]"""
import os, sys, json, copy
import numpy as np
from scipy.optimize import minimize
os.environ.setdefault("MODE", "curve")
import feel_robust as FR, peak_match as PM, bellbox as BB, opt_c07_quiet as Q7
LOUD_T = float(os.environ.get("LOUD_T", -36.5)); DC_T = float(os.environ.get("DC_T", 1.035))
W_VOL = float(os.environ.get("W_VOL", 0.05))   # per litre of box
W_PK = float(os.environ.get("W_PK", 0.0))       # per dB rms of peak-height difference (2-6, 8)
BOUNDS = dict(mouth_mm=(60, 110), box_d_mm=(120, 260), box_L_mm=(60, 320),
              r1=(.05, 5), r2=(.05, 5), r3=(.05, 5), r4=(.05, 5), r5=(.05, 10),
              vent_d_mm=(6, 30), vent_L_mm=(10, 200), muff_cc=(50, 1500), conn_d_mm=(6, 30), conn_L_mm=(10, 200),
              muff2_cc=(50, 1500), out_d_mm=(6, 30), out_L_mm=(10, 200), tune_L_mm=(-60, 60))
FREE = os.environ.get("FREE")   # comma list: only these are searched, others stay at the start value
KEYS = FREE.split(",") if FREE else list(BOUNDS); BASE = {}; FCM = Q7.E.Model(PM.FC, n=140)


def to_p(x):
    p = dict(BASE)
    for k, v in zip(KEYS, x):
        lo, hi = BOUNDS[k]; p[k] = lo + (hi - lo) / (1 + np.exp(-v))
    return p


def from_p(p):
    u = [np.clip((p[k] - BOUNDS[k][0]) / (BOUNDS[k][1] - BOUNDS[k][0]), 1e-3, 1 - 1e-3) for k in KEYS]
    return np.array([np.log(v / (1 - v)) for v in u])


def metrics(p):
    d = dict(model="bellbox", bb=p)
    ev, _ = BB.load(d)
    z = ev(FCM)[0] if True else None
    curve = float(np.sqrt(np.mean((PM.WC * (20 * np.log10(abs(z)) - PM.LZT)) ** 2)))
    pk, hh = PM.peaks(BB.evaluate(PM.Q7.E.Model(PM.F, n=140), p)[0], True)
    cents = 1200 * np.log2(pk / PM.PT); metrics.dh = hh - PM.HT
    dc, loud = FR.static(d, "bbopt")
    vol = np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] * 1e-6 + (p["muff_cc"] + p["muff2_cc"]) * 1e-3
    return curve, cents, dc, loud, vol


def J(x):
    p = to_p(x); c, ce, dc, ld, vol = metrics(p)
    dh = metrics.dh[[0, 1, 2, 3, 4, 6]]   # peak height difference (dB), partials 2-6, 8
    return W_PK * float(np.sqrt(np.mean(dh ** 2))) + c + float(np.sqrt(np.mean(ce[:7] ** 2))) / 5 + 3 * max(0, ld - LOUD_T) + 200 * max(0, dc - DC_T) + W_VOL * vol


if __name__ == "__main__":
    out = sys.argv[1]
    p0 = dict(BB.DEFAULT); p0.update(FR.load(sys.argv[2])["bb"] if len(sys.argv) > 2 else {})
    for kv in os.environ.get("SET", "").split(","):   # e.g. SET="box_d_mm=150,box_L_mm=120"
        if kv: k, v = kv.split("="); p0[k] = float(v)
    BASE.update(p0)
    x0 = from_p(p0); print("start", J(x0), metrics(p0)[2:], flush=True)
    best = [1e9, None]
    def cb(x):
        v = J(x)
        if v < best[0]:
            best[0], best[1] = v, x; c, ce, dc, ld, vol = metrics(to_p(x))
            print(f"J {v:.3f} dh {np.round(metrics.dh[:7],1)} curve {c:.2f} cents {np.round(ce[:7],0)} dc {dc:.3f} loud {ld:.1f} vol {vol:.1f} L", flush=True)
            json.dump(dict(model="bellbox", bb=to_p(x), status="computed: bellbox_opt.py (1D, plan A)"), open(out, "w"), indent=1)
    r = minimize(J, x0, method="Powell", callback=cb, options=dict(maxiter=int(os.environ.get("ITERS", 6)), xtol=1e-2, ftol=1e-3))
    cb(r.x)
