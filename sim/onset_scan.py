"""From-rest onset count per note (lip frequency ratio 0.65-1.1 x target,
pm 3/5/7 kPa = 30 tries): how many tries start ON the target note (+-50 c).
Quick screen of 'does this note speak'; computed (1D + one-mass lip).
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/onset_scan.py c08_try_h.json ... -> stdout"""
import sys, numpy as np
from multiprocessing import Pool
import loudness_a as LA, lip_sim as L
RAT = (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1)
LAB = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]


def job(a):
    k, n = a; t = LA.TARGETS[n]; c = 0
    for pm in (3000., 5000., 7000.):
        for r in RAT:
            p, _ = L.simulate(k, t * r, pm); f0, rms, _ = L.analyse(p, pm)
            c += rms > 50 and abs(1200 * np.log2(max(f0, 1) / t)) < 50
    return k, n, c


if __name__ == "__main__":
    f, mods = LA.models(sys.argv[1:])
    for k in mods:
        L._Z[k] = np.fft.irfft(mods[k][0], L.NFFT)[:L.NFFT // 2]
    with Pool() as pool:
        R = pool.map(job, [(k, n) for k in mods for n in range(7)])
    for k in mods:
        print(f"{k:12s} " + " ".join(f"{LAB[n]}:{c:2d}" for kk, n, c in R if kk == k) + "  (/30)")
