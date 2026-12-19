"""How EASILY the note changes (名器 = holds the slot AND slurs lightly).
Uses the glide of slur_glide.py (same model), finer pitch tracking (10 ms).
For every transition between neighbouring partials n -> n+1 (glide up) and
n+1 -> n (glide down):
  gap_ms     time with no sustained tone between leaving n and landing on n+1
  settle_ms  time from leaving +-100 cents of n until staying within +-25 cents
             of the new note's plateau pitch for 50 ms
  release    lip frequency (cents re. the OLD note) at which it lets go
Small gap/settle = light, clean slur.  Computed (one-mass lip, 1D), not measured.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/slur_transitions.py -> results/slur_transitions.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lip_sim as L, slot_metric as S, slur_glide as G

P = 116.5 * np.arange(2, 9)
LAB = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]
NAMES = ["trumpet", "C02-NF", "C04", "E2B-0.4"]


def job(a):
    k, pm, up = a
    p, flt = G.simulate_glide(k, pm, up)
    return k, pm, up, G.track(p, flt, win=0.01)


def which(f):
    if f <= 0:
        return -1
    c = 1200 * np.log2(f / P)
    i = int(np.argmin(abs(c)))
    return i if abs(c[i]) < 100 else -2          # -2 = sounding but off-slot


def transitions(tr, up):
    dt = 0.005                                   # hop = win/2
    lab = np.array([which(f) for f in tr[:, 1]])
    out = []
    order = range(6) if up else range(6, 0, -1)
    for n in order:
        m = n + 1 if up else n - 1
        on_n = np.where(lab == n)[0]; on_m = np.where(lab == m)[0]
        if len(on_n) == 0 or len(on_m) == 0:
            out.append(dict(frm=LAB[n], to=LAB[m], ok=False)); continue
        # last frame of n before the first m that comes after it
        later_m = on_m[on_m > on_n[0]]
        if len(later_m) == 0:
            out.append(dict(frm=LAB[n], to=LAB[m], ok=False)); continue
        first_m = later_m[0]; last_n = on_n[on_n < first_m].max()
        gap = int(np.sum(lab[last_n + 1:first_m] == -1)) * dt * 1e3
        # plateau pitch of new note: median of next 200 ms on m
        seg = [i for i in range(first_m, min(first_m + 40, len(lab))) if lab[i] == m]
        f_pl = np.median(tr[seg, 1])
        settle = None
        for i in range(first_m, len(lab) - 10):
            if all(lab[j] == m and abs(1200 * np.log2(tr[j, 1] / f_pl)) < 25 for j in range(i, i + 10)):
                settle = (i - last_n) * dt * 1e3; break
        rel = 1200 * np.log2(tr[last_n, 0] / P[n])
        out.append(dict(frm=LAB[n], to=LAB[m], ok=True, gap_ms=gap, settle_ms=settle, release_cents=float(rel)))
    return out


if __name__ == "__main__":
    Zs = S.impedances()
    for k in NAMES:
        L._Z[k] = np.fft.irfft(Zs[k], L.NFFT)[: L.NFFT // 2]
    jobs = [(k, pm, up) for k in NAMES for pm in (2000.0, 4000.0) for up in (True, False)]
    with Pool() as pool:
        R = pool.map(job, jobs, chunksize=1)
    res = {}
    for k, pm, up, tr in R:
        t = transitions(tr, up)
        res[f"{k}@{pm:.0f}{'up' if up else 'down'}"] = t
        cells = " ".join(f"{x['frm']}>{x['to']}:" + ("FAIL" if not x["ok"] else f"{x['gap_ms']:.0f}/{x['settle_ms'] if x['settle_ms'] is not None else float('nan'):.0f}")
                         for x in t)
        print(f"{k:8s} {pm/1000:.0f}kPa {'up  ' if up else 'down'} {cells}")
    json.dump(dict(note="gap_ms silent time in the transition; settle_ms leave old -> stable new (+-25c, 50 ms)",
                   results=res), open(os.path.join(HERE, "results/slur_transitions.json"), "w"), indent=1)
