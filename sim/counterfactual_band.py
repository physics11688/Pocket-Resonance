"""Which frequency band of Z(f) is responsible for the remaining feel gap?
(computed, counterfactual -- not a buildable design)

C04 matches the trumpet at the 7 playing peaks but still scores below it on the
nonlinear lip metrics (slur_glide / slur_transitions).  The lips only see Z(f),
so the gap must be somewhere else in Z.  Here hybrid impedances are built that
are C04 everywhere except one band, where they are replaced by the trumpet's
(smooth cross-fade over 1/3 octave), and the same glide simulation is run:
  C04+lo  : trumpet below ~170 Hz (pedal region, 80 Hz peak)
  C04+hi  : trumpet above ~1.2 kHz (bell-smoothed region, no ripple)
  C04+mid : trumpet 170 Hz-1.2 kHz (the playing peaks themselves)
If a band swap moves the metrics to the trumpet's values, that band is worth
designing for.  Metrics: slot width / hysteresis summed over C4..C6 and silent
gap / settle summed over all neighbouring slurs, at 2 and 4 kPa, up+down.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/counterfactual_band.py
       -> results/counterfactual_band.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lip_sim as L, slot_metric as S, slur_glide as G, slur_transitions as T


def weight(f, lo, hi, oct_fade=1 / 3):
    """1 inside [lo, hi], 0 outside, raised-cosine fade over oct_fade octaves."""
    def step(x, edge):                      # 0 below edge/2^(fade/2) .. 1 above
        u = np.clip((np.log2(np.maximum(x, 1e-3) / edge) + oct_fade / 2) / oct_fade, 0, 1)
        return 0.5 - 0.5 * np.cos(np.pi * u)
    return step(f, lo) * (1 - step(f, hi))


BANDS = {"C04+lo": (1.0, 170.0), "C04+mid": (170.0, 1200.0), "C04+hi": (1200.0, 1e6),
         "C04+lo+hi": None}


def hybrids(Zs, f):
    out = {k: Zs[k] for k in ("trumpet", "C04")}
    for k, b in BANDS.items():
        w = weight(f, 1.0, 170.0) + weight(f, 1200.0, 1e6) if b is None else weight(f, *b)
        out[k] = Zs["C04"] * (1 - w) + Zs["trumpet"] * w
    return out


def job(a):
    k, pm, up = a
    p, flt = G.simulate_glide(k, pm, up)
    return k, pm, up, G.track(p, flt), G.track(p, flt, win=0.01)


def summarise(R, k, pm):
    rec = {u: [r for r in R if r[0] == k and r[1] == pm and r[2] == u][0] for u in (True, False)}
    up, dn = G.ranges(rec[True][3]), G.ranges(rec[False][3])
    width = hyst = 0.0; held = 0
    for a, b in zip(up, dn):
        if a is None and b is None:
            continue
        held += 1
        lo = min(x["lo"] for x in (a, b) if x); hi = max(x["hi"] for x in (a, b) if x)
        ov = (min(a["hi"], b["hi"]) - max(a["lo"], b["lo"])) if (a and b) else 0.0
        width += hi - lo; hyst += (hi - lo) - max(ov, 0)
    tr = T.transitions(rec[True][4], True) + T.transitions(rec[False][4], False)
    fails = sum(not x["ok"] for x in tr)
    gap = sum(x["gap_ms"] for x in tr if x["ok"])
    settle = sum(x["settle_ms"] for x in tr if x["ok"] and x["settle_ms"] is not None)
    c4g4 = sum(x["gap_ms"] for x in tr if x["ok"] and {x["frm"], x["to"]} == {"C4", "G4"})
    return dict(partials_held=held, width_sum=width, hysteresis_sum=hyst, slur_fail=fails,
                gap_total_ms=gap, gap_C4G4_ms=c4g4, gap_other_ms=gap - c4g4, settle_total_ms=settle)


if __name__ == "__main__":
    f = np.fft.rfftfreq(L.NFFT, 1 / L.FS); f[0] = 0.5
    Zs = hybrids(S.impedances(), f)
    names = list(Zs)
    for k in names:
        L._Z[k] = np.fft.irfft(Zs[k], L.NFFT)[: L.NFFT // 2]
    jobs = [(k, pm, up) for k in names for pm in (2000.0, 4000.0) for up in (True, False)]
    with Pool() as pool:
        R = pool.map(job, jobs, chunksize=1)
    res = {}
    print(f"{'':10s} {'kPa':>3s} held width hyst fail gapC4G4 gapOther settle")
    for k in names:
        for pm in (2000.0, 4000.0):
            s = summarise(R, k, pm); res[f"{k}@{pm:.0f}"] = s
            print(f"{k:10s} {pm/1000:3.0f} {s['partials_held']:4d} {s['width_sum']:5.0f} {s['hysteresis_sum']:4.0f} "
                  f"{s['slur_fail']:4d} {s['gap_C4G4_ms']:7.0f} {s['gap_other_ms']:8.0f} {s['settle_total_ms']:6.0f}")
    json.dump(dict(note="computed counterfactual: C04 with one band of Z replaced by the trumpet's", results=res),
              open(os.path.join(HERE, "results/counterfactual_band.json"), "w"), indent=1)
