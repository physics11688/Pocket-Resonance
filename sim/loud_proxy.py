"""Fast A-weighted loudness proxy for optimisers (computed).

loudness_a.py plays every note with the lip model on every candidate: too slow
inside an optimiser.  Here the trumpet is played ONCE per note (same scan as
loudness_a) and its input-flow harmonics U_k at f_k are stored.  For any device
the outlet flow at f_k is taken as U_k * |U_out/U_in|_device, the far field
~ f_k * |U_out| (monopole), A-weighted and summed; relative to the trumpet's own
bell with the same input flow.  |U_out/U_in| of the device is the MAXIMUM over +-1.5 % of
f_k (trumpet: mean) (the device plays slightly off the trumpet's pitch, and its leak peaks are
narrow).  Validated against loudness_a.py in the worklog.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/loud_proxy.py   (builds the table)
       import loud_proxy as LP; LP.freqs(); LP.rel_dBA(f, g_dev, g_trumpet)"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
TABLE = os.path.join(HERE, "results", "loud_proxy_trumpet.json")
SPREAD = np.linspace(-0.015, 0.015, 21)   # fine: chamber/tube leak peaks are a few Hz wide


def build():
    import loudness_a as LA, lip_sim as L
    from multiprocessing import Pool
    f, mods = LA.models([])
    Z, G = mods["trumpet"]; LA.GRID["trumpet"] = (f, Z, G)
    L._Z["trumpet"] = np.fft.irfft(Z, L.NFFT)[: L.NFFT // 2]
    out = []
    for pm in LA.PMS:
        for n, tgt in enumerate(LA.TARGETS):
            best = None
            for r in LA.RATIOS:
                p, _ = L.simulate("trumpet", tgt * r, pm); f0, rms, _ = L.analyse(p, pm)
                if rms > 50 and abs(1200 * np.log2(max(f0, 1) / tgt)) < 50 and (best is None or rms > best[1]):
                    best = (f0, rms, p)
            if best is None:
                continue
            tail = best[2][-int(0.15 * L.FS):]; tail = (tail - tail.mean()) * np.hanning(len(tail))
            P = np.fft.rfft(tail); fr = np.fft.rfftfreq(len(tail), 1 / L.FS)
            f0 = best[0]; harm = []
            for k in range(1, int(8000 / f0) + 1):
                s = abs(fr - k * f0) < f0 / 2
                if not s.any():
                    continue
                j = np.argmax(abs(P) * s)
                zi = np.interp(fr[j], f, Z.real) + 1j * np.interp(fr[j], f, Z.imag)
                harm.append([k * f0, float(abs(P[j] / zi))])
            out.append(dict(note=n, pm=pm, f0=f0, harmonics=harm))
    json.dump(dict(status="computed: trumpet lip-model input flow harmonics", notes=out), open(TABLE, "w"), indent=1)
    return out


_T = None


def table():
    global _T
    if _T is None:
        _T = json.load(open(TABLE))["notes"]
    return _T


def a_weight(f):
    f2 = f * f
    ra = 12194 ** 2 * f2 * f2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return ra * 10 ** (2.0 / 20)


def freqs():
    """all frequencies the proxy needs (add them to the model grid)."""
    return np.unique(np.concatenate([np.array(h["harmonics"])[:, 0][:, None] * (1 + SPREAD)[None, :] for h in table()]).ravel())


def rel_dBA(f, g_dev, g_tr, pm=None):
    """per (note, pm): device dB(A) re trumpet. f must contain freqs()."""
    res = []
    for h in table():
        if pm is not None and h["pm"] != pm:
            continue
        H = np.array(h["harmonics"]); fk = H[:, 0][:, None] * (1 + SPREAD)[None, :]
        idx = np.searchsorted(f, fk.ravel()).clip(0, len(f) - 1).reshape(fk.shape)
        w = (H[:, 0] * H[:, 1] * a_weight(H[:, 0])) ** 2
        # device: worst case in the window (its pitch may sit on a narrow leak
        # peak; the 5-point mean of the first version missed 2.6 kHz chamber
        # modes and under-read C4/C6 by ~18 dB); trumpet: mean.
        gd = np.max(g_dev[idx] ** 2, axis=1); gt = np.mean(g_tr[idx] ** 2, axis=1)
        res.append(10 * np.log10(np.sum(w * gd) / np.sum(w * gt)))
    return np.array(res)


if __name__ == "__main__":
    print(len(build()), "note/pm entries;", len(freqs()), "frequencies")
