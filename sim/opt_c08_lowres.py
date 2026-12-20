"""C08: blowing resistance equal to the trumpet's (owner: 「いやだから抵抗」).

C07 breakdown (sim/opt_c07_quiet.dc, 0.2 / 0.4 L/s, mouthpiece excluded):
  trumpet 9.2 / 33.8 Pa;  C07 49 / 198 Pa, of which main bore 10 / 37 Pa and
  ~60 % are sudden contraction/expansion losses (k = 2 per tube) at the
  three tubes of the muffler.  At forte the device was ~6x the trumpet.
C08 keeps the C07 two-chamber topology but every tube gets
  - a rounded bell-mouth inlet (short cone 1.5d -> d over 0.75 d, k_in 0.05)
  - a 5 deg half-angle conical diffuser outlet (d -> 1.6 d, length 3.43 d):
    exit loss 1/AR^2 = 0.15 + diffuser loss 0.2 * (1 - 1/AR^2) = 0.17
  => k = 0.37 per tube instead of 2 (textbook values, Idelchik-type; to be
     measured), both cones included in the ACOUSTIC chain as well.
Tubes may be wider (up to 20 mm) and longer.  Objective = C07 terms with
quietness kept (leak power mean <= LEAK_MEAN) and the static pressure drop
constrained to the trumpet's curve: dc(q) <= trumpet(q) + margin at 0.1, 0.2,
0.3, 0.4 L/s (mouthpiece common to both, not included).
1D, computed only.  Usage: OPENBLAS_NUM_THREADS=1 python3 sim/opt_c08_lowres.py
-> sim/results/c08_lowres.json (OUT=...)"""
import os, sys, json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "review"))
import opt_c07_quiet as Q7
_cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import resistance_check as R
os.chdir(_cwd)
B, E, A, O = Q7.B, Q7.E, Q7.A, Q7.O
N, FLOW = Q7.N, Q7.FLOW
AR = 1.6 ** 2
K_IN, K_OUT = 0.05, 1 / AR ** 2 + 0.2 * (1 - 1 / AR ** 2)
LEAK_MEAN = float(os.environ.get("LEAK_MEAN", -46.0))
LEAK_MAX = float(os.environ.get("LEAK_MAX", -33.0))
V_TOT = float(os.environ.get("V_TOT", 450.0))
MARGIN = float(os.environ.get("MARGIN", 1.0))      # Pa over trumpet at 0.2 L/s (scaled with q^2)
RELF = float(os.environ.get("RELF", 1.0))          # allowed factor on the trumpet bore's own drop
W_DC = float(os.environ.get("W_DC", 0.4))
# RELT: cap on the WHOLE player-felt drop incl. the common mouthpiece,
# dc_dev(q) <= RELT*(mp+trumpet)(q) - mp(q)  (owner 2026-12-20: 抵抗は1.1倍まで).
# 0 = use RELF/MARGIN form.
RELT = float(os.environ.get("RELT", 0.0))
CH_R1 = CH_R2 = float(os.environ.get("CH_R", 30.0))
# spurious resonances between the partials (C08h had a 95 MPa.s/m3 peak at
# 955 Hz, 90 cents above C6, and C6 stopped speaking from rest): penalise
# |Z| above SPUR x trumpet away from the 7 peaks, 170-1400 Hz.  0 = off.
W_P8 = float(os.environ.get("W_P8", 0.0))
# bleed physical length incl. bell-mouth + diffuser: its half-wave resonance
# (C08h: 188 mm -> ~950 Hz) lands just above C6.  Cap it (mm); 0 = off.
BLEED_TOT_MAX = float(os.environ.get("BLEED_TOT_MAX", 0.0))
W_SPUR = float(os.environ.get("W_SPUR", 0.0)); SPUR = float(os.environ.get("SPUR", 1.25))
CH_R1 = CH_R2 = float(os.environ.get("CH_R", 30.0))
START = os.environ.get("START", "c07_try_a.json")
OUTFILE = os.environ.get("OUT", "c08_lowres.json")
NAMES = Q7.NAMES
QS = (1e-4, 2e-4, 3e-4, 4e-4, 5e-4)


def tube(w, d, L, flow=FLOW):
    """bell-mouth inlet + cylinder L + 5 deg diffuser; lengths in mm."""
    a = d * .0005
    return A.chain([A.cone(w, 1.5 * a, a, .75 * d * .001), A.cyl(w, a, L * .001),
                    A.cone(w, a, 1.6 * a, 3.43 * d * .001),
                    A.series_R((K_IN + K_OUT) * A.RHO * flow / (np.pi * a * a) ** 2)])


ABS = int(os.environ.get("ABS", 0))
# LOUD_MAX: per-note A-weighted loudness re trumpet (loud_proxy.py, both 3 and
# 5 kPa tables) must stay below this [dB(A)].  None = off.  Owner 2026-12-20:
# "テレビの音くらいまで" ~ ff 65-70 dB(A) at 1 m ~ -35 dB(A) re trumpet;
# proxy error vs loudness_a ~ +-4 dB, so -38 is used.
# PEAK_W: per-partial weight (7 values) on the |Z| and phase match at the peaks
# and on the +-NEAR_HZ window (g4: G4 push-back 16 % weak, Bb5 slot narrow).
PEAK_W = np.array([float(v) for v in os.environ.get("PEAK_W", "1,1,1,1,1,1,1").split(",")])
LOUD_MAX = float(os.environ["LOUD_MAX"]) if os.environ.get("LOUD_MAX") else None
W_LOUD = float(os.environ.get("W_LOUD", 0.5))


def absorber(w, d, L):
    """Flow-free dead-end narrow tube (closed far end) shunted at the bore's
    closed end: viscothermal loss damps the upper resonances like the bell's
    radiation would, without adding ANY static resistance.  d, L in mm."""
    T = A.cyl(w, d * .0005, L * .001)
    y = T[1, 0] / T[0, 0]                     # input admittance, closed end
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    return np.array([[one, zero], [y, one]])


MPP_T_MM = float(os.environ.get("MPP_T_MM", 1.0))   # printed plate thickness (fixed)


def mpp_shunt(w, hole_d, n_holes, cav_cc, t_mm=None):
    """Flow-free 'bell substitute' (2026-12-21, Claude, hypothesis): n_holes
    micro-perforations of diameter hole_d [mm] through a t_mm plate in the bore
    wall at its downstream end, backed by a sealed cavity cav_cc.  Maa's MPP
    impedance (r + jm) summed over the holes; the cavity is a lumped
    compliance.  Below ~1/(2 pi R C) the cavity is reactive (little damping);
    above it the holes act as a resistance across the bore -> lowers the Q of
    the upper resonances the way the bell's radiation does.  No static
    resistance (dead end, no through-flow).  Not measured."""
    t_mm = MPP_T_MM if t_mm is None else t_mm
    d, t = hole_d * 1e-3, t_mm * 1e-3; n = max(1.0, n_holes)
    k = d * np.sqrt(w * A.RHO / (4 * A.ETA))
    # Maa (1998), specific impedance times porosity (porosity cancels for N holes)
    r = 32 * A.ETA * t / (A.RHO * A.C * d * d) * (np.sqrt(1 + k * k / 32) + np.sqrt(2) / 32 * k * d / t)
    m = w * t / A.C * (1 + 1 / np.sqrt(9 + k * k / 2) + 0.85 * d / t)
    z = A.RHO * A.C * (r + 1j * m) / (n * np.pi * d * d / 4) + A.RHO * A.C ** 2 / (1j * w * cav_cc * 1e-6)
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    return np.array([[one, zero], [1 / z, one]])


def mesh_shunt(w, R_M, cav_cc):
    """Non-resonant 'bell substitute' (2026-12-21, Claude, hypothesis): a
    flow-resistive sheet (woven metal/polyester mesh, NOT foam) of total acoustic
    resistance R_M [MPa s/m^3] in the bore wall, backed by a sealed cavity
    cav_cc.  y = 1/(R + 1/(jwC)): below 1/(2 pi R C) its real part grows as
    w^2 C^2 R, like the bell's radiation loss, so the upper resonances are
    damped more than the low ones without a resonance of its own (sheet mass
    neglected).  Dead end: no static resistance.  Not measured."""
    z = R_M * 1e6 + A.RHO * A.C ** 2 / (1j * w * cav_cc * 1e-6)
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    return np.array([[one, zero], [1 / z, one]])


def term_chain(w, t):
    bd, bL, V1, cd, cL, V2, od, oL = t[:8]
    seq = ([absorber(w, t[8], t[9])] if len(t) >= 10 else []) + ([mpp_shunt(w, t[10], t[11], t[12])] if len(t) >= 13 and t[11] > 0 else [])
    seq += ([mesh_shunt(w, t[13], t[14])] if len(t) == 15 else []) + [tube(w, bd, bL), E.chamber(w, V1, CH_R1), tube(w, cd, cL), E.chamber(w, V2, CH_R2), tube(w, od, oL)]
    a_exit = 1.6 * od * .0005
    seq += [A.cyl(w, a_exit, .6 * a_exit)]            # end correction of the flared exit
    return A.chain(seq), a_exit


def bore_with_shunt(m, p, n, x, S):
    """review/e05_broadband.matrix with the 2x2 shunt S inserted at fraction x
    of the bore length (0 = mouthpiece end, 1 = termination end)."""
    a = np.interp((np.arange(n) + .5) / n, np.linspace(0, 1, len(p) - 1), p[:-1]) * .001
    k = int(np.clip(round(x * n), 0, n))
    seg = [A.cyl(m.w, r, p[-1] / n) for r in a]
    return A.chain([A.mouthpiece(m.w), A.cone(m.w, .0044, a[0], .01, n=5)] + seg[:k] + [S] + seg[k:])


def evaluate(m, p, t, n=110):
    T, a = term_chain(m.w, t)
    if len(t) >= 16:   # mesh_shunt placed along the bore at fraction t[15]
        bore = bore_with_shunt(m, p, n, t[15], mesh_shunt(m.w, t[13], t[14]))
    else:
        bore = B.matrix(m, p, n=n)
    z, u = A.zin_and_uout(A.mm(bore, T), A.z_rad(m.w, a))
    return z, abs(u * z)


def dc(p, t, q=FLOW, stress=False):
    rough, mult, kf = (1e-4, 2, 1.5) if stress else (0., 1, 1.)
    def drop(d, l):
        s = np.pi * (d * .0005) ** 2; v = q / s; re = A.RHO * v * d * .001 / A.ETA
        return (mult * O._darcy(re, rough / (d * .001)) * (l + .75 * d) / d + (K_IN + K_OUT) * kf) * A.RHO * v * v / 2
    return B.friction(p, q, rough, mult) + drop(t[0], t[1]) + drop(t[3], t[4]) + drop(t[6], t[7])


def physical_mm(t):
    """tube lengths including inlet cone and diffuser."""
    return {n: t[i] + 4.18 * t[i - 1] for i, n in ((1, "bleed_total_mm"), (4, "conn_total_mm"), (7, "outlet_total_mm"))}


if __name__ == "__main__":
    dense = E.Model(np.arange(100., 6000.01, 1.), n=140)
    pi = find_peaks(abs(dense.zt[dense.f < 3700]))[0]
    peaks = np.array([dense.f[pi[np.argmin(abs(dense.f[pi] - t))]] for t in E.TARGET])
    # 8th resonance (trumpet ~1021 Hz, unplayed) also pinned: when it drifts
    # down toward C6 (C08h: 955 Hz) C6 stops speaking from rest.
    P8 = float(dense.f[pi[np.argmin(abs(dense.f[pi] - 1021))]]) if W_P8 else None
    f = np.unique(np.r_[np.arange(170, 6001, 5.), peaks, np.ravel(peaks[:, None] + np.array([-10, -5., 5., 10.])[None, :])])
    if LOUD_MAX is not None:
        import loud_proxy as LP
        f = np.unique(np.r_[f, LP.freqs()])
    if P8:
        f = np.unique(np.r_[f, P8 + np.array([-10, -5., 0., 5., 10.])])
    m = E.Model(f, n=140); idx = np.searchsorted(f, peaks)
    i8 = np.searchsorted(f, P8) if P8 else None
    near = np.min(abs(f[:, None] - peaks), axis=1) <= 10
    # NEAR_HZ > 10: also match the complex Z over +-NEAR_HZ around each partial
    # (d1/d4: an absorber resonance split the Bb5 peak; |Z| AT the peak still
    # matched, Bb5 no longer spoke).  Separate weight W_NEAR.
    NEAR_HZ = float(os.environ.get("NEAR_HZ", 10)); W_NEAR = float(os.environ.get("W_NEAR", 0.9))
    wide = (np.min(abs(f[:, None] - peaks), axis=1) <= NEAR_HZ) & ~near
    wide_w = PEAK_W[np.argmin(abs(f[:, None] - peaks), axis=1)][wide]
    high = (f > 1000) & (f <= 3400); low = f <= 1000
    in6 = f <= 6000
    bands = [(f >= lo) & (f < hi) for lo, hi in ((400, 1000), (1000, 2000), (2000, 4000), (4000, 6001))]
    scale = np.maximum(1e6, abs(m.zt))
    spur = (f >= 170) & (f <= 1400) & ~near
    st = json.load(open(os.path.join(HERE, "results", START)))
    x0 = np.r_[st["main"], list(st["termination"].values())]
    lo = np.r_[np.full(N, 3.6), 1.25, 6.0, 40, 40, 6.0, 40, 40, 6.0, 40]
    hi = np.r_[np.full(N, 10.), 1.50, 20., 400, 400, 20., 400, 400, 20., 400]
    if ABS:
        if len(x0) == len(lo):
            x0 = np.r_[x0, 3.0, 80.]
        # ABS_LMAX: keep the absorber's own quarter-wave above the playing range
        # (b1-b4: 98 mm sat on Bb5 and Bb5 stopped speaking).
        lo = np.r_[lo, 2.0, 15.]; hi = np.r_[hi, 6.0, float(os.environ.get("ABS_LMAX", 250.))]
    cap = np.array([RELF * R.trumpet(q) + MARGIN * (q / 2e-4) ** 2 for q in QS])
    if RELT:
        cap = np.array([RELT * (R.mp(q) + R.trumpet(q)) - R.mp(q) for q in QS])

    def error(x):
        p, t = x[:N + 1], x[N + 1:]
        z, g = evaluate(m, p, t)
        r = z[idx] / m.zt[idx]; d = E.db(g, m.gt)
        er = (z - scale) / (z + scale) - (m.zt - scale) / (m.zt + scale)
        leak = [max(10 * np.log10(np.mean(10 ** (d[s] / 10))) - LEAK_MEAN, 0) for s in bands]
        over = np.array([dc(p, t, q) for q in QS]) - cap
        return np.r_[4 * PEAK_W * np.log(abs(r)), 5 * PEAK_W * np.angle(r), .9 * er[near].real, .9 * er[near].imag,
                     W_NEAR * wide_w * er[wide].real, W_NEAR * wide_w * er[wide].imag,
                     .4 * er[high].real, .4 * er[high].imag, .36 * er[low].real, .36 * er[low].imag,
                     .3 * np.maximum(d[idx] - (LEAK_MEAN + 5), 0),
                     .02 * np.maximum(d[(f >= 400) & in6] - LEAK_MAX, 0),
                     (W_LOUD * np.maximum(LP.rel_dBA(f, g, m.gt) - LOUD_MAX, 0) if LOUD_MAX is not None else []), .3 * np.array(leak),
                     .16 * np.diff(p[:-1], 2), W_DC * np.maximum(over, 0) / (cap / cap[1]),
                     .05 * max(t[2] + t[5] - V_TOT, 0),
                     (2.0 * max(t[1] + 4.18 * t[0] - BLEED_TOT_MAX, 0) if BLEED_TOT_MAX else 0.),
                     (W_P8 * np.r_[np.log(abs(z[i8] / m.zt[i8])), np.angle(z[i8] / m.zt[i8])] if P8 else []),
                     W_SPUR * np.maximum(np.log(abs(z[spur]) / abs(m.zt[spur]) / SPUR), 0)]

    fit = least_squares(error, np.clip(x0, lo + 1e-8, hi - 1e-8), bounds=(lo, hi), max_nfev=int(os.environ.get("NFEV", 160)),
                        x_scale="jac", ftol=2e-6, xtol=2e-6, verbose=1)
    x = fit.x; p, t = x[:N + 1], x[N + 1:]
    z, g = evaluate(dense, p, t, n=160)
    i = [np.argmin(abs(dense.f - q)) for q in peaks]
    r = z[i] / dense.zt[i]; d = E.db(g, dense.gt)
    res = dict(status="1D computed only; not printed/measured; minor-loss k from textbook values", model="c08",
               main=p.tolist(), termination=dict(zip(NAMES + ["absorber_d_mm", "absorber_L_mm"], t.tolist())), physical=physical_mm(t),
               chamber_r_mm=[CH_R1, CH_R2], k_tube=K_IN + K_OUT,
               dc_curve=dict(q_Lps=[q * 1e3 for q in QS], device_Pa=[dc(p, t, q) for q in QS],
                             trumpet_Pa=[R.trumpet(q) for q in QS], stress_device_Pa=[dc(p, t, q, True) for q in QS]),
               dc_Pa=dc(p, t), same_f_ratio=np.abs(r).tolist(), phase_deg=np.angle(r, deg=True).tolist(),
               target_transfer_dB=d[i].tolist(), leak=Q7.leak_stats(dense.f, d),
               main_cc=float(B.vol(p)), chambers_cc=float(t[2] + t[5]),
               settings=dict(LEAK_MEAN=LEAK_MEAN, LEAK_MAX=LEAK_MAX, V_TOT=V_TOT, MARGIN=MARGIN, RELF=RELF, W_DC=W_DC, W_SPUR=W_SPUR, RELT=RELT, SPUR=SPUR, W_P8=W_P8, PEAK_W=PEAK_W.tolist(), LOUD_MAX=LOUD_MAX, NEAR_HZ=NEAR_HZ, W_NEAR=W_NEAR, W_LOUD=W_LOUD, BLEED_TOT_MAX=BLEED_TOT_MAX, START=START))
    import loud_proxy as LP
    fl = np.unique(np.r_[np.arange(50, 8001, 2.), LP.freqs()]); ml = E.Model(fl, n=140)
    zl, gl = evaluate(ml, p, t, n=160)
    res["loud_proxy_dBA"] = {"3kPa": LP.rel_dBA(fl, gl, ml.gt, pm=3000.).tolist(), "5kPa": LP.rel_dBA(fl, gl, ml.gt, pm=5000.).tolist()}
    json.dump(res, open(os.path.join(HERE, "results", OUTFILE), "w"), indent=1)
    print(json.dumps({k: (np.round(v, 2).tolist() if isinstance(v, (list, float)) else v) for k, v in res.items() if k != "main"}, indent=0))
