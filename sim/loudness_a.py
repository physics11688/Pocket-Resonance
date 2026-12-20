"""How loud is the device really?  A-weighted level of the whole played tone.
(computed: 1D + one-mass lip; not measured)

The quietness target so far (outlet volume velocity at the 7 FUNDAMENTALS,
equal input volume velocity, vs trumpet) ignores the harmonics.  A real tone
has strong harmonics up to several kHz and the ear (A-weighting) is most
sensitive at 1-4 kHz, exactly where foam-free reactive mufflers leak through
their tube resonances.  Here, for every instrument and note:
  1. the lip model plays the note on that instrument (scan of lip frequency,
     loudest on-target tone kept) at mouth pressure pm,
  2. mouthpiece pressure spectrum P(f) -> input flow U_in = P / Z_in,
  3. outlet flow U_out = U_in * |U_out/U_in| (1D transfer, same models as the
     optimisers), far-field ~ f * U_out (monopole for both outlet and bell:
     the trumpet's bell directivity is ignored, i.e. the trumpet is if anything
     underestimated at high f),
  4. A-weighted power sum 50 Hz-8 kHz.
Result: dB(A) of each device relative to the trumpet, same note, same pm.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/loudness_a.py [c06_try_b.json ...]
-> results/loudness_a.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "review"))
import lip_sim as L
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import e05_broadband as B
import slotting_onset as SO
import opt_c04_feel as C
import muffler_nofoam as M
os.chdir(_cwd)

TARGETS = SO.TARGETS
RATIOS = (0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0)
PMS = (3000.0, 5000.0)
GRID = {}          # name -> (f, Z, G)


def a_weight_db(f):
    f2 = f * f
    ra = 12194 ** 2 * f2 * f2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return 20 * np.log10(np.maximum(ra, 1e-30)) + 2.0


def models(files):
    f = np.fft.rfftfreq(L.NFFT, 1 / L.FS); f[0] = .5
    m = B.E.Model(f, n=140)
    out = {"trumpet": (m.zt, m.gt)}
    c = json.load(open(os.path.join(HERE, "results/c04_feel.json")))
    C.CH_R = 21.0
    out["C04"] = C.evaluate(m, np.array(c["main"]), np.array(list(c["termination"].values())), n=160)
    spec = dict(SO.NF_SPEC, out_L=.1509, ch_L=92.3e-6 / (np.pi * (.042 / 2) ** 2))
    z, u = M.evaluate(spec, Tb=m.main, w=m.w); out["C02-NF-CAD"] = (z, abs(z * u))
    import opt_c07_quiet as Q7
    for fn in files:
        out[fn.replace(".json", "")] = Q7.load(fn)[0](m)
    return f, out


def job(a):
    name, n, pm = a
    f, Z, G = GRID[name]; tgt = TARGETS[n]
    best = None
    for r in RATIOS:
        p, _ = L.simulate(name, tgt * r, pm)
        f0, rms, _ = L.analyse(p, pm)
        if rms < 50 or abs(1200 * np.log2(max(f0, 1) / tgt)) > 50:
            continue
        if best is None or rms > best[1]:
            best = (r, rms, p)
    if best is None:
        return name, n, pm, None
    tail = best[2][-int(0.15 * L.FS):]; tail = (tail - tail.mean()) * np.hanning(len(tail))
    P = np.fft.rfft(tail); fr = np.fft.rfftfreq(len(tail), 1 / L.FS)
    s = (fr > 50) & (fr < 8000)
    Zi = np.interp(fr[s], f, Z.real) + 1j * np.interp(fr[s], f, Z.imag)
    Gi = np.interp(fr[s], f, G)
    uo = abs(P[s] / Zi) * Gi
    far = fr[s] * uo                                       # ~ radiated pressure (monopole)
    lvl = 10 * np.log10(np.sum((far * 10 ** (a_weight_db(fr[s]) / 20)) ** 2))
    lin = 10 * np.log10(np.sum(far ** 2))
    # share of A-weighted power above 1 kHz
    wA = (far * 10 ** (a_weight_db(fr[s]) / 20)) ** 2
    hi = float(wA[fr[s] > 1000].sum() / wA.sum())
    return name, n, pm, dict(ratio=best[0], mp_rms_Pa=float(best[1]), dBA=float(lvl), dB_lin=float(lin), A_share_above_1k=hi)


if __name__ == "__main__":
    f, mods = models(sys.argv[1:])
    for k, (Z, G) in mods.items():
        GRID[k] = (f, Z, G); L._Z[k] = np.fft.irfft(Z, L.NFFT)[: L.NFFT // 2]
    jobs = [(k, n, pm) for k in mods for n in range(7) for pm in PMS]
    with Pool() as pool:
        R = pool.map(job, jobs, chunksize=1)
    res = {f"{k}|{n}|{pm:.0f}": v for k, n, pm, v in R}
    lab = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]
    summary = {}
    for pm in PMS:
        print(f"--- pm {pm/1000:.0f} kPa: dB(A) re trumpet (fundamental-only metric in brackets n/a) / A-power share >1 kHz")
        for k in mods:
            if k == "trumpet":
                continue
            row = []
            for n in range(7):
                a, t = res[f"{k}|{n}|{pm:.0f}"], res[f"trumpet|{n}|{pm:.0f}"]
                row.append(None if (a is None or t is None) else (a["dBA"] - t["dBA"], a["A_share_above_1k"]))
            summary[f"{k}@{pm:.0f}"] = row
            print(f"{k:12s} " + " ".join(f"{l}:{'  --- ' if r is None else f'{r[0]:5.1f}/{r[1]:.2f}'}" for l, r in zip(lab, row)))
    json.dump(dict(status="computed (1D + one-mass lip); monopole radiation for outlet and bell",
                   note="summary: per note (dB(A) re trumpet, share of device A-weighted power above 1 kHz)",
                   summary=summary, raw=res), open(os.path.join(HERE, "results/loudness_a.json"), "w"), indent=1)
