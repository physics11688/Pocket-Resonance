"""Nonlinear slotting with memory (lip slur glide) -- computed, not measured.

Real "ツボ" is felt while a note is ALREADY sounding: the bore holds the pitch
against a change of lip tension, and lets go only with hysteresis.  Earlier
regime sweeps started every run from rest and could not see this.
Here the one-mass lip model of lip_sim.py (same equations) keeps sounding
while its natural frequency glides slowly (log) 165 -> 1000 Hz and back down,
at constant mouth pressure.  The played pitch (zero crossings, 30 ms windows)
shows plateaus = slots.
Per partial n (played within +-100 cents of n*116.5): lip-frequency range held
on the way up and on the way down (cents), their union = slot width, pitch
slope inside the plateau (0 = fully held), and the overlap of up/down ranges
(hysteresis).  Instruments: trumpet, C02-NF, C04, E2B-0.4 (1D impedances).
Note (ChatGPT review): FFT-truncated impulse response, DC not exact.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/slur_glide.py -> results/slur_glide.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lip_sim as L
import slot_metric as S

FS = L.FS
P = 116.5 * np.arange(2, 9)
T_GLIDE = 10.0
F0, F1 = 165.0, 1000.0


def simulate_glide(name, pm, up=True):
    if L._LOOP and not os.environ.get("LIP_SLOW"):
        n = int((T_GLIDE + 0.3) * FS); s = np.maximum(0.0, (np.arange(n) - int(0.3 * FS)) / (T_GLIDE * FS))
        flt = F0 * (F1 / F0) ** s if up else F1 * (F0 / F1) ** s; return L.fast_loop(name, flt, pm, int(0.02 * FS))[0], flt
    z = L.impulse(name); K = len(z); z0 = z[0]; zr = z[1:][::-1].copy()
    n = int((T_GLIDE + 0.3) * FS)
    U = np.zeros(n + K); p = np.zeros(n); flt = np.zeros(n)
    Ql, h0, b = L.LIP["Ql"], L.LIP["h0"], L.LIP["b"]
    dt = 1 / FS; h, v = h0, 0.0; sq = np.sqrt(2 / L.RHO); nr = int(0.02 * FS); n0 = int(0.3 * FS)
    for i in range(n):
        s = max(0.0, (i - n0) / (T_GLIDE * FS))
        fl = F0 * (F1 / F0) ** s if up else F1 * (F0 / F1) ** s
        flt[i] = fl; wl = 2 * np.pi * fl; mu = L.LIP["mu300"] * 300.0 / fl
        pmi = pm * min(1.0, i / nr)
        hist = zr[-(K - 1):] @ U[i + 1:i + K]
        k = b * max(h, 0.0) * sq; D = pmi - hist
        if k == 0.0:
            Ui = 0.0
        elif D >= 0:
            Ui = k * (-z0 * k + np.sqrt((z0 * k) ** 2 + 4 * D)) / 2
        else:
            Ui = -k * (-z0 * k + np.sqrt((z0 * k) ** 2 - 4 * D)) / 2
        U[i + K] = Ui; pi = z0 * Ui + hist; p[i] = pi
        a = (pmi - pi) / mu - wl / Ql * v - wl * wl * (h - h0)
        v += a * dt; h += v * dt
    return p, flt


def track(p, flt, win=0.03):
    w = int(win * FS); out = []
    for s in range(int(0.3 * FS), len(p) - w, w // 2):
        seg = p[s:s + w] - p[s:s + w].mean()
        if seg.std() < 50:            # silent (< 50 Pa rms)
            out.append((flt[s + w // 2], 0.0)); continue
        zc = np.where((seg[:-1] < 0) & (seg[1:] >= 0))[0]
        if len(zc) < 3:
            out.append((flt[s + w // 2], 0.0)); continue
        x = zc + seg[zc] / (seg[zc] - seg[zc + 1])  # sub-sample
        out.append((flt[s + w // 2], FS * (len(x) - 1) / (x[-1] - x[0])))
    return np.array(out)


def job(a):
    name, pm, up = a
    p, flt = simulate_glide(name, pm, up)
    return name, pm, up, track(p, flt)


def ranges(tr):
    res = []
    for t in P:
        c = 1200 * np.log2(np.maximum(tr[:, 1], 1) / t)
        on = (tr[:, 1] > 0) & (abs(c) < 100)
        if on.sum() < 2:
            res.append(None); continue
        fl = 1200 * np.log2(tr[on, 0] / t)
        slope = float(np.polyfit(fl, c[on], 1)[0]) if np.ptp(fl) > 20 else None
        res.append(dict(lo=float(fl.min()), hi=float(fl.max()), slope=slope,
                        pitch_lo=float(c[on].min()), pitch_hi=float(c[on].max())))
    return res


def cell(l, r):
    if r is None:
        return f"{l}:   ---    "
    sl = r["slope"] if r["slope"] is not None else float("nan")
    return f"{l}:{r['width']:4.0f}/{r['hysteresis']:3.0f}/{sl:.2f}"


if __name__ == "__main__":
    Zs = S.impedances()
    keep = ["trumpet", "C02-NF", "C04", "E2B-0.4"]
    for k in keep:
        L._Z[k] = np.fft.irfft(Zs[k], L.NFFT)[: L.NFFT // 2]
    jobs = [(k, pm, up) for k in keep for pm in (2000.0, 4000.0) for up in (True, False)]
    with Pool() as pool:
        R = pool.map(job, jobs, chunksize=1)
    out = {}
    lab = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]
    for k in keep:
        for pm in (2000.0, 4000.0):
            up = ranges([r for r in R if r[0] == k and r[1] == pm and r[2]][0][3])
            dn = ranges([r for r in R if r[0] == k and r[1] == pm and not r[2]][0][3])
            rows = []
            for i in range(7):
                a, b = up[i], dn[i]
                if a is None and b is None:
                    rows.append(None); continue
                lo = min(x["lo"] for x in (a, b) if x); hi = max(x["hi"] for x in (a, b) if x)
                ov = (min(a["hi"], b["hi"]) - max(a["lo"], b["lo"])) if (a and b) else 0.0
                sl = [x["slope"] for x in (a, b) if x and x["slope"] is not None]
                rows.append(dict(width=hi - lo, hysteresis=(hi - lo) - max(ov, 0), up=a, down=b,
                                 slope=float(np.mean(sl)) if sl else None))
            out[f"{k}@{pm:.0f}"] = rows
            print(f"{k:8s} {pm/1000:.0f}kPa " + " ".join(cell(l, r) for l, r in zip(lab, rows)))
    json.dump(dict(note="width = lip-frequency range (cents) holding the partial (up U down); hysteresis = part held only in one direction; slope 0 = held",
                   results=out), open(os.path.join(HERE, "results/slur_glide.json"), "w"), indent=1)
