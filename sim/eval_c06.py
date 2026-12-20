"""C06 (low static resistance) vs C04 / trumpet on the nonlinear lip metrics
(slot width / hysteresis / slur gaps, same glide as slur_glide.py) and the
mean-flow loss.  Computed (1D + one-mass lip), not measured.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/eval_c06.py [c06_try_b.json ...]
-> results/eval_c06.json"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lip_sim as L, slot_metric as S, counterfactual_band as CF

FILES = sys.argv[1:] or ["c06_try_a.json", "c06_try_b.json"]


def z_of(fname, f):
    cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
    import e05_broadband as B
    os.chdir(cwd)
    r = json.load(open(os.path.join(HERE, "results", fname)))
    os.environ["CH_R"] = str(r.get("chamber_r_mm", 21.0))
    import importlib, opt_c04_feel as C
    C = importlib.reload(C)
    m = B.E.Model(f, n=140)
    return C.evaluate(m, np.array(r["main"]), np.array(list(r["termination"].values())), n=160)[0]


if __name__ == "__main__":
    f = np.fft.rfftfreq(L.NFFT, 1 / L.FS); f[0] = 0.5
    Zs = S.impedances(); Zs = {k: Zs[k] for k in ("trumpet", "C04")}
    for fn in FILES:
        Zs[fn.replace(".json", "")] = z_of(fn, f)
    for k in Zs:
        L._Z[k] = np.fft.irfft(Zs[k], L.NFFT)[: L.NFFT // 2]
    jobs = [(k, pm, up) for k in Zs for pm in (2000.0, 4000.0) for up in (True, False)]
    with Pool() as pool:
        R = pool.map(CF.job, jobs, chunksize=1)
    res = {}
    print(f"{'':12s} {'kPa':>3s} held width hyst fail gapC4G4 gapOther settle")
    for k in Zs:
        for pm in (2000.0, 4000.0):
            s = CF.summarise(R, k, pm); res[f"{k}@{pm:.0f}"] = s
            print(f"{k:12s} {pm/1000:3.0f} {s['partials_held']:4d} {s['width_sum']:5.0f} {s['hysteresis_sum']:4.0f} "
                  f"{s['slur_fail']:4d} {s['gap_C4G4_ms']:7.0f} {s['gap_other_ms']:8.0f} {s['settle_total_ms']:6.0f}")
    json.dump(dict(note="computed: one-mass lip glide metrics", results=res),
              open(os.path.join(HERE, "results/eval_c06.json"), "w"), indent=1)
