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
ROBUST_LOUD = os.environ.get("ROBUST_LOUD", "0") == "1"
W_PH = float(os.environ.get("W_PH", 0.0))       # per deg |Z|-weighted rms phase difference 200-1100 Hz
# (lip_phase_noise.py: +2 deg on the trumpet's own Z in 220-600 Hz moves C5 +15 cents in the lip model)
W_Q = float(os.environ.get("W_Q", 0.0))         # per rms of ln(Q/Q_trumpet), partials 2-6, 8
W_PK = float(os.environ.get("W_PK", 0.0))       # per dB rms of peak-height difference (2-6, 8)
BOUNDS = dict(mouth_mm=(60, 110), box_d_mm=(120, 260), box_L_mm=(60, 320),
              r1=(.05, 5), r2=(.05, 5), r3=(.05, 5), r4=(.05, 5), r5=(.05, 10),
              vent_d_mm=(6, 30), vent_L_mm=(10, 200), muff_cc=(50, 1500), conn_d_mm=(6, 30), conn_L_mm=(10, 200),
              muff2_cc=(50, 1500), out_d_mm=(6, 30), out_L_mm=(10, 200), tune_L_mm=(-60, 60),
              d1=(-.25, .25), d2=(-.25, .25), d3=(-.25, .25), d4=(-.25, .25), d5=(-.25, .25), d6=(-.25, .25))
FREE = os.environ.get("FREE")   # comma list: only these are searched, others stay at the start value
# WARP_C: score the device at the printed/bent +WARP_C cent shift (review_v2 uses +2.5)
WARP = 2 ** (float(os.environ.get("WARP_C", 0.0)) / 1200); W_CENT = float(os.environ.get("W_CENT", 0.2))
KEYS = FREE.split(",") if FREE else list(BOUNDS); BASE = {}; FCM = Q7.E.Model(PM.FC / WARP, n=140); FPM = Q7.E.Model(PM.F / WARP, n=140)


def to_p(x):
    p = dict(BASE)
    for k, v in zip(KEYS, x):
        lo, hi = BOUNDS[k]; p[k] = lo + (hi - lo) / (1 + np.exp(-v))
    return p


def from_p(p):
    u = [np.clip((p[k] - BOUNDS[k][0]) / (BOUNDS[k][1] - BOUNDS[k][0]), 1e-3, 1 - 1e-3) for k in KEYS]
    return np.array([np.log(v / (1 - v)) for v in u])


def qwidth(z):
    """Q (peak / -3 dB width) of partials 2..8 on the PM.F grid."""
    a = np.abs(z); out = []
    for i in range(2, 9):
        s = np.where((PM.F > 116.5 * i * .92) & (PM.F < 116.5 * i * 1.08))[0]; j = s[np.argmax(a[s])]
        h = a[j] / np.sqrt(2); lo = hi = j
        while lo > 0 and a[lo] > h: lo -= 1
        while hi < len(a) - 1 and a[hi] > h: hi += 1
        out.append(PM.F[j] / (PM.F[hi] - PM.F[lo]))
    return np.array(out)


QT = None; ZTC = None


def metrics(p):
    d = dict(model="bellbox", bb=p)
    ev, _ = BB.load(d)
    z = ev(FCM)[0] if True else None
    curve = float(np.sqrt(np.mean((PM.WC * (20 * np.log10(abs(z)) - PM.LZT)) ** 2)))
    ph = np.degrees(np.angle(z / ZTC)); sg = []
    for c in (233.1, 349.6, 466.2, 582.7, 699.3, 932.3):   # partials 2-6, 8: |Z|-weighted SIGNED phase within +-3 %
        b = (PM.FC > c * .97) & (PM.FC < c * 1.03); wb = np.abs(ZTC[b]); sg.append(float(np.sum(wb * ph[b]) / np.sum(wb)))
    metrics.sg = np.array(sg); metrics.ph = float(np.sqrt(np.mean(metrics.sg ** 2)))
    zp = BB.evaluate(FPM, p)[0]; pk, hh = PM.peaks(zp, True); metrics.qr = qwidth(zp) / QT
    cents = 1200 * np.log2(pk / PM.PT); metrics.dh = hh - PM.HT
    dc, loud = FR.static(d, "bbopt")
    if ROBUST_LOUD:   # muffler volumes and vent diameter at their print tolerance (+-3 %, +-0.15 mm)
        for k, fac in (("muff_cc", 1.03), ("muff_cc", 0.97), ("muff2_cc", 1.03), ("muff2_cc", 0.97), ("vent_d_mm", None)):
            q = dict(p)
            if fac: q[k] = p[k] * fac
            else: q[k] = p[k] + 0.15
            loud = max(loud, FR.static(dict(model="bellbox", bb=q), "bbopt_r")[1])
    vol = np.pi * (p["box_d_mm"] / 2) ** 2 * p["box_L_mm"] * 1e-6 + (p["muff_cc"] + p["muff2_cc"]) * 1e-3
    return curve, cents, dc, loud, vol


def J(x):
    p = to_p(x); c, ce, dc, ld, vol = metrics(p)
    dh = metrics.dh[[0, 1, 2, 3, 4, 6]]   # peak height difference (dB), partials 2-6, 8
    qr = np.log(metrics.qr[[0, 1, 2, 3, 4, 6]])
    return W_PH * metrics.ph + W_Q * float(np.sqrt(np.mean(qr ** 2))) + W_PK * float(np.sqrt(np.mean(dh ** 2))) + c + float(np.sqrt(np.mean(ce[[0, 1, 2, 3, 4, 6]] ** 2))) * W_CENT + 3 * max(0, ld - LOUD_T) + 200 * max(0, dc - DC_T) + W_VOL * vol


if __name__ == "__main__":
    QT = qwidth(Q7.E.Model(PM.F, n=140).zt); ZTC = Q7.E.Model(PM.FC, n=140).zt
    out = sys.argv[1]
    p0 = dict(BB.DEFAULT); p0.update({f"d{i}": 0.0 for i in range(1, 7)}); p0.update(FR.load(sys.argv[2])["bb"] if len(sys.argv) > 2 else {})
    for kv in os.environ.get("SET", "").split(","):   # e.g. SET="box_d_mm=150,box_L_mm=120"
        if kv: k, v = kv.split("="); p0[k] = float(v)
    BASE.update(p0)
    x0 = from_p(p0); print("start", J(x0), metrics(p0)[2:], flush=True)
    best = [1e9, None]
    def cb(x):
        v = J(x)
        if v < best[0]:
            best[0], best[1] = v, x; c, ce, dc, ld, vol = metrics(to_p(x))
            print(f"J {v:.3f} ph {np.round(metrics.sg,1)} Qr {np.round(metrics.qr,2)} dh {np.round(metrics.dh[:7],1)} curve {c:.2f} cents {np.round(ce[:7],0)} dc {dc:.3f} loud {ld:.1f} vol {vol:.1f} L", flush=True)
            json.dump(dict(model="bellbox", bb=to_p(x), status="computed: bellbox_opt.py (1D, plan A)"), open(out, "w"), indent=1)
    r = minimize(J, x0, method="Powell", callback=cb, options=dict(maxiter=int(os.environ.get("ITERS", 6)), xtol=1e-2, ftol=1e-3))
    cb(r.x)
