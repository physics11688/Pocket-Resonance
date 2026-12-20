"""Match the device's resonance frequencies to the trumpet's by adjusting the
main bore (16 radii + length): Gauss-Newton with finite-difference Jacobian
and Tikhonov damping (computed, 1D input impedance incl. mouthpiece).

Why: the lip-model search (C14/C15) left G4 ~-35 c flat and C4 ~+25 c sharp
and stalled; the resonance peaks show the cause directly (e.g. C14: peak 2
+22 c, peak 5 -26 c, peak 8 -37 c re trumpet).  Peaks i = 2..10 (partials of
116.5 Hz) of |Z| are compared at the +2.5 cent 3D shift.
Usage: python3 sim/peak_match.py <start.json> <out.json> [lambda]"""
import os, sys, json, copy
import numpy as np
import feel_robust as FR
import opt_c07_quiet as Q7
F = np.arange(60, 1700, 0.25)
NP = list(range(2, int(os.environ.get("NPMAX", 10)) + 1))
W = np.array([1.0 if i <= 9 else float(os.environ.get("W_HI", .2)) for i in NP])
W_H = float(os.environ.get("W_H", 0.0))   # weight per dB of peak height difference (0 = frequencies only)
SC = 2 ** (2.5 / 1200)


def peaks(z, heights=False):
    a = np.log(np.abs(z)); out = []; hh = []
    for i in NP:
        idx = np.where((F > 116.5 * i * .92) & (F < 116.5 * i * 1.08))[0]
        j = idx[np.argmax(a[idx])]
        y0, y1, y2 = a[j - 1:j + 2]; den = y0 - 2 * y1 + y2
        dj = float(np.clip(.5 * (y0 - y2) / den, -.5, .5)) if den < 0 else 0.0
        out.append(F[j] + dj * (F[1] - F[0])); hh.append(y1 - .25 * (y0 - y2) * dj)
    return (np.array(out), np.array(hh) * 20 / np.log(10)) if heights else np.array(out)


PT, HT = peaks(Q7.E.Model(F, n=140).zt, True)


DC_T, LOUD_T = 1.035, -35.5
# MODE=curve: match log|Z| itself over FC (dB), weighted towards the trumpet's peaks
MODE = os.environ.get("MODE", "peaks")
FC = np.arange(150, float(os.environ.get("FCMAX", 1450)), 1.0)
_zt = np.abs(Q7.E.Model(FC, n=140).zt); LZT = 20 * np.log10(_zt)
WC = np.sqrt(np.clip(_zt / np.median(_zt), .2, 20)); WC *= np.sqrt(len(PT) / np.sum(WC ** 2)) * float(os.environ.get("W_C", 3.0))


def resid(d, full=True):
    """cents re trumpet for peaks 2..10, then hinge rows for static resistance
    (1 per 0.001 above DC_T) and loudness (5 per dB above LOUD_T)."""
    if MODE == "curve":
        zc = FR.EV.z_of(FR._file(d, "pm"), FC / SC)
        r = WC * (20 * np.log10(np.abs(zc)) - LZT)
        if not full:
            return r
        dcr, loud = FR.static(d, "pmS")
        return np.r_[r, 1000 * max(0, dcr - DC_T), 5 * max(0, loud - LOUD_T)]
    z = FR.EV.z_of(FR._file(d, "pm"), F / SC)
    p, hgt = peaks(z, True)
    r = 1200 * np.log2(p / PT)
    if W_H:
        r = np.r_[r, W_H * (hgt - HT)]
    if not full:
        return r
    dcr, loud = FR.static(d, "pmS")
    return np.r_[r, 1000 * max(0, dcr - DC_T), 5 * max(0, loud - LOUD_T)]


def vec(d):
    return np.r_[np.array(d["main"][:-1]), d["main"][-1] * 1000]


def put(d, x):
    d = copy.deepcopy(d); d["main"] = [float(v) for v in x[:-1]] + [float(x[-1]) / 1000]; return d


if __name__ == "__main__":
    d = FR.load(sys.argv[1]); out = sys.argv[2]; lam = float(sys.argv[3]) if len(sys.argv) > 3 else 30.0
    d = {k: d[k] for k in ("model", "main", "termination", "chamber_r_mm", "k_tube") if k in d}
    x0 = vec(d); x = x0.copy(); h = np.r_[np.full(len(x) - 1, .05), 1.0]
    hist = []
    for it in range(int(os.environ.get("ITERS", 8))):
        r = resid(put(d, x)); J = np.zeros((len(r), len(x)))
        for k in range(len(x)):
            xp = x.copy(); xp[k] += h[k]; J[:, k] = (resid(put(d, xp)) - r) / h[k]
        Wf = np.ones(len(r)) if MODE == "curve" else np.r_[W, np.ones(len(r) - len(W))]
        A = (Wf[:, None] * J); b = -Wf * r
        # damping on the total change from the start (mm), keeps the bore close
        D = np.r_[np.ones(len(x) - 1), .05]
        M = A.T @ A + lam * np.diag(D ** 2); g = A.T @ b - lam * (D ** 2) * (x - x0)
        dx = np.linalg.solve(M, g); s_ = max(1.0, np.max(np.abs(dx[:-1])) / 0.25, abs(dx[-1]) / 4.0)
        x = x + dx / s_; x[:-1] = np.maximum(x[:-1], 2.0)
        rn = resid(put(d, x))
        if MODE == "curve":
            pk = 1200 * np.log2(peaks(FR.EV.z_of(FR._file(put(d, x), "pm"), F / SC)) / PT)
            print(f"it {it} curve rms {np.sqrt(np.mean(r[:-2]**2)):.2f} -> {np.sqrt(np.mean(rn[:-2]**2)):.2f}  peaks {np.round(pk,1)} "
                  f"dc/loud rows {np.round(rn[-2:],1)} max dr {np.max(np.abs(x[:-1]-x0[:-1])):.3f} dL {x[-1]-x0[-1]:+.2f}", flush=True)
            hist.append(dict(it=it, peaks=pk.tolist())); continue
        print(f"it {it} rms {np.sqrt(np.mean(r[:len(NP)]**2)):.1f} -> {np.sqrt(np.mean(rn[:len(NP)]**2)):.1f}  resid {np.round(rn,1)}  "
              f"max dr {np.max(np.abs(x[:-1]-x0[:-1])):.3f} mm  dL {x[-1]-x0[-1]:+.2f} mm", flush=True)
        hist.append(dict(it=it, resid=rn.tolist()))
    dn = put(d, x); dcr, loud = FR.static(dn, "pmS")
    print("static", round(dcr, 4), "loud", round(loud, 1), "dr", np.round(x[:-1] - x0[:-1], 3))
    json.dump(dict(dn, settings=dict(MODE=MODE, NP=NP, W=W.tolist(), W_H=W_H, FCMAX=float(FC[-1] + 1)), status="computed: peak frequencies matched to trumpet (peak_match.py), lip model not yet checked",
                   start=os.path.basename(sys.argv[1]), lam=lam, peaks_trumpet=PT.tolist(), history=hist,
                   dc_max=dcr, loud_max=loud), open(out, "w"), indent=1)
