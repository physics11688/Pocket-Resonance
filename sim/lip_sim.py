"""
Time-domain lip-reed simulation: does the practice device *play* like a trumpet?

Lips: one-mass outward-striking valve (standard brass model, e.g. Elliott &
Bowsher 1982, Cullen et al. 2000, Velut et al. 2017):

    h'' + (wl/Ql) h' + wl^2 (h - h0) = (pm - p) / mu
    U = b h sqrt(2 (pm - p) / rho)      (Bernoulli, sign-aware, h >= 0)
    p = z * U                           (convolution with the impulse
                                         response of the resonator input
                                         impedance seen from the lips)

The same lips are coupled to four "resonators":
    trumpet      reference Bb trumpet model
    B01          Claude closed-pipe v0.1 (cad/, sim/): closed pipe + bleed + muffler
    C02          closed-pipe v0.2 candidate (sim/opt_v02_bore.py -> results/v02_bore.json)
    A01          ChatGPT parallel three-cavity (prototypes/A01), via the independent
                 1D model sim/a01_1d_review.py (not the 3D FV model)
    mouthpiece   mouthpiece alone (free buzzing)
    resistive    mouthpiece + BERP-like throttle (resistance only)

Outputs (in ../figures and ../docs/data):
    regime map   played frequency vs lip resonance frequency ("slotting")
    thresholds   minimum mouth pressure to sustain each partial
    attack       time to reach 90 % of steady amplitude

Usage: python3 sim/lip_sim.py [--quick]   -> sim/results/lip_sim.json
"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
import acoustics as A

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FS = 44100
NFFT = 2**14
RHO = A.RHO

# lip parameters (same for every resonator -> fair comparison)
LIP = dict(Ql=5.0, h0=1.0e-4, b=8.0e-3, mu300=1.5)

DEVICE_P = dict(bore_d=9.5e-3, L=1.255, bleed_d=3e-3, bleed_L=0.10, U0=2e-4,
                ch_d=42e-3, ch_L=0.072, out_d=2.5e-3, out_L=2.5e-3, n_out=7,
                R_out=2e6, end_d=15.8e-3, end_L=0.059, end_taper=0.02)


def impedance(name, f):
    w = 2 * np.pi * f
    if name == "trumpet":
        T, ZL, _ = A.trumpet(w)
        return A.zin_and_uout(T, ZL)[0]
    if name in ("device", "B01"):
        return A.device(w, DEVICE_P)[0]
    if name == "C02":
        import json, opt_v02_bore as O
        x = json.load(open(os.path.join(ROOT, "sim/results/v02_bore.json")))["x"]
        return O.zin(x, w, A.mouthpiece(w))
    if name.startswith("bore:"):           # any optimiser result json, e.g. bore:v03_bore.json
        import json, opt_v02_bore as O
        x = json.load(open(os.path.join(ROOT, "sim/results", name[5:])))["x"]
        return O.zin(x, w, A.mouthpiece(w))
    if name == "A01":
        import a01_1d_review
        return a01_1d_review.a01(w)[0]
    if name == "mouthpiece":
        return A.zin_and_uout(A.mouthpiece(w), A.z_rad(w, 4.4e-3))[0]
    if name == "resistive":
        # mouthpiece -> small chamber (10 mm x 25 mm) -> 2.5 mm throttle to air
        S = np.pi * 1.25e-3**2
        T = A.chain([A.mouthpiece(w), A.cyl(w, 5e-3, 25e-3),
                     A.cyl(w, 1.25e-3, 3e-3), A.series_R(RHO * 2e-4 / S**2)])
        return A.zin_and_uout(T, A.z_rad(w, 1.25e-3))[0]
    raise ValueError(name)


_Z = {}


def impulse(name):
    if name not in _Z:
        f = np.fft.rfftfreq(NFFT, 1 / FS)
        f[0] = 0.5
        Z = impedance(name, f)
        z = np.fft.irfft(Z, NFFT) * FS          # impulse response [Pa per m3/s * s]
        z = z / FS                               # discrete: p[n] = sum z[k] U[n-k]
        _Z[name] = z[: NFFT // 2]
    return _Z[name]


try:
    import numba
    _jit = numba.njit(cache=True)
except ImportError:
    _jit = None


def _loop(z0, zr, U, p, hs, flt, muk, fixed, pm, nr, Ql, h0, b, dt, sq):
    """time loop shared by simulate and slur_glide.simulate_glide (flt = lip frequency per sample)."""
    K = len(zr) + 1; h = h0; v = 0.0
    for i in range(len(p)):
        fl = flt[i]; wl = 2 * np.pi * fl; mu = muk / fl; pmi = pm * min(1.0, i / nr)
        hist = np.dot(zr, U[i + 1:i + K]); k = b * max(h, 0.0) * sq; D = pmi - hist
        if k == 0.0: Ui = 0.0
        elif D >= 0: Ui = k * (-z0 * k + np.sqrt((z0 * k) ** 2 + 4 * D)) / 2
        else: Ui = -k * (-z0 * k + np.sqrt((z0 * k) ** 2 - 4 * D)) / 2
        U[i + K] = Ui; pi = z0 * Ui + hist; p[i] = pi
        v += ((pmi - pi) / mu - wl / Ql * v - wl * wl * (h - h0)) * dt; h += v * dt; hs[i] = h


_LOOP = _jit(_loop) if _jit else None


def fast_loop(name, flt, pm, nr):
    z = np.ascontiguousarray(impulse(name)); K = len(z); n = len(flt); U = np.zeros(n + K); p = np.zeros(n); hs = np.zeros(n)
    _LOOP(float(z[0]), z[1:][::-1].copy(), U, p, hs, np.asarray(flt, float), LIP["mu300"] * 300.0, True, float(pm), nr, float(LIP["Ql"]), float(LIP["h0"]), float(LIP["b"]), 1.0 / FS, float(np.sqrt(2 / RHO)))
    return p, hs


def simulate(name, fl, pm, T=0.45, ramp=0.02, record=False):
    if _LOOP and not os.environ.get("LIP_SLOW"):
        p, hs = fast_loop(name, np.full(int(T * FS), float(fl)), pm, int(ramp * FS)); return p, (hs if record else None)
    z = impulse(name)
    K = len(z)
    z0 = z[0]
    zr = z[1:][::-1].copy()                      # for dot with U history
    n = int(T * FS)
    U = np.zeros(n + K)                          # K leading zeros
    p = np.zeros(n)
    wl = 2 * np.pi * fl
    mu = LIP["mu300"] * 300.0 / fl
    Ql, h0, b = LIP["Ql"], LIP["h0"], LIP["b"]
    dt = 1.0 / FS
    h, v = h0, 0.0
    hs = np.zeros(n) if record else None
    nr = int(ramp * FS)
    sq = np.sqrt(2 / RHO)
    for i in range(n):
        pmi = pm * min(1.0, i / nr)
        hist = zr[-(K - 1):] @ U[i + 1:i + K]    # sum_{k>=1} z[k] U[i-k]
        k = b * max(h, 0.0) * sq
        D = pmi - hist
        if k == 0.0:
            Ui = 0.0
        elif D >= 0:
            x = (-z0 * k + np.sqrt((z0 * k) ** 2 + 4 * D)) / 2
            Ui = k * x
        else:
            y = (-z0 * k + np.sqrt((z0 * k) ** 2 - 4 * D)) / 2
            Ui = -k * y
        U[i + K] = Ui
        pi = z0 * Ui + hist
        p[i] = pi
        # lip: symplectic Euler
        a = (pmi - pi) / mu - wl / Ql * v - wl * wl * (h - h0)
        v += a * dt
        h += v * dt
        if record:
            hs[i] = h
    return p, hs


def analyse(p, pm):
    tail = p[-int(0.15 * FS):]
    ac = tail - tail.mean()
    rms = np.sqrt(np.mean(ac**2))
    if rms < 0.02 * pm:
        return 0.0, rms, np.nan
    win = np.hanning(len(ac))
    sp = np.abs(np.fft.rfft(ac * win, 8 * len(ac)))
    fr = np.fft.rfftfreq(8 * len(ac), 1 / FS)
    m = (fr > 60) & (fr < 1500)
    # fundamental: strongest of low peaks, verified by autocorrelation
    ac2 = np.correlate(ac, ac, "full")[len(ac) - 1:]
    lo, hi = int(FS / 1500), int(FS / 60)
    lag = lo + np.argmax(ac2[lo:hi])
    f0 = FS / lag
    # refine with spectrum near f0
    mm_ = (fr > f0 * 0.95) & (fr < f0 * 1.05)
    if mm_.any():
        f0 = fr[mm_][np.argmax(sp[mm_])]
    # attack: time to reach 90 % of steady rms (envelope over 10 ms frames)
    fr_len = int(0.01 * FS)
    env = np.array([np.std(p[j:j + fr_len]) for j in range(0, len(p) - fr_len, fr_len // 2)])
    t90 = np.argmax(env >= 0.9 * rms) * (fr_len // 2) / FS
    return f0, rms, t90


def _regime_job(args):
    name, fl, pm = args
    p, _ = simulate(name, fl, pm)
    return (name, fl, pm) + analyse(p, pm)


def _thresh_job(args):
    name, fl = args
    lo, hi = 300.0, 15000.0
    p, _ = simulate(name, fl, hi, T=0.3)
    f0, rms, _ = analyse(p, hi)
    if f0 == 0:
        return name, fl, np.nan, np.nan
    for _ in range(7):
        mid = np.sqrt(lo * hi)
        p, _ = simulate(name, fl, mid, T=0.3)
        f, r, _ = analyse(p, mid)
        if f > 0:
            hi, f0 = mid, f
        else:
            lo = mid
    return name, fl, hi, f0


# "mouthpiece" and "resistive" are available but the one-mass lip model cannot
# reproduce free buzzing (a known limitation), so they are not run by default.
NAMES = ["trumpet", "B01", "C02", "A01"]
PARTIALS = 116.5 * np.arange(2, 9)

if __name__ == "__main__":
    quick = "--quick" in sys.argv
    os.makedirs(os.path.join(ROOT, "sim", "results"), exist_ok=True)
    nfl = 40 if quick else 110
    fls = np.geomspace(170, 1000, nfl)
    jobs = [(nm, fl, pm) for nm in NAMES for fl in fls for pm in (3000.0, 6000.0)]
    with Pool() as pool:
        reg = pool.map(_regime_job, jobs, chunksize=4)
        tj = [(nm, t * r) for nm in NAMES for t in PARTIALS for r in (0.62, 0.67, 0.72, 0.77, 0.82)]
        thr = pool.map(_thresh_job, tj, chunksize=2)
    out = dict(lip=LIP, names=NAMES, regime=[list(map(float, r[1:])) + [r[0]] for r in reg],
               threshold=[[t[0], float(t[1]), float(t[2]), float(t[3])] for t in thr])
    json.dump(out, open(os.path.join(ROOT, "sim", "results", "lip_sim.json"), "w"))
    print("saved sim/results/lip_sim.json")
