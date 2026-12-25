"""Plan T, bundle version (tv2): same acoustics as tv.py, but
 - any number of bore radius points a0..aN (uniform along L_mm), any number of closed branches,
 - the breath may leave through a side vent at position vx (fraction of L_mm; 1 = at the end cavity, as tv.py),
 - static loss calibrated on 3D laminar CFD of the whole air column (cfd/path_dc.py), bends included for BOTH
   the device (runs-1 U-bends) and the trumpet (2 U-bends, valves ignored),
 - occupancy of a bottle-sized body (66 x 160 mm, walls 1.5 mm shared between neighbours).
Computed (1D acoustics + CFD-calibrated loss), not measured.  Design dict: {"model": "tv2", "tv": {...}}."""
import os, sys, re, functools
import numpy as np, numba
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import acoustics as A, tv, opt_c08_lowres as C8
_c = os.getcwd(); os.chdir(os.path.join(HERE, "review")); import resistance_check as RC; os.chdir(_c)
WALL = 1.5; D_OUT, H_OUT, REC = 66.0, 164.0, 24.0   # body outside; REC: mouthpiece receiver sunk into run 1
K_BEND, K_TR, K_IN, K_OUT = 1.6, 1.25, 0.5, 1.3      # CFD fits at 0.3 L/s (see cfd/path_dc.py); per 180-degree bend / inlet diffusion
QS = np.arange(1, 6) * 1e-4


def radii(p):
    n = 1 + max(int(k[1:]) for k in p if re.fullmatch(r"a\d+", k)); return np.array([p[f"a{i}"] for i in range(n)])


def branches(p):
    return sorted((p[f"b{i}x"], p[f"b{i}L"], p[f"b{i}d"]) for i in range(tv._nb(p)))


@numba.njit(cache=True, fastmath=True)
def _chain(w, r, l, sh, Y, sr, RHO, C, ETA):
    """product of 2x2 matrices: for each piece i: shunt admittance Y[sh[i]] (if sh>=0), series resistance sr[i]
    (if >0), then lossy cylinder r[i], l[i] (if l>0)."""
    n = len(w); o = np.empty((4, n), np.complex128)
    for f in range(n):
        a, b, c, d = 1 + 0j, 0j, 0j, 1 + 0j; wf = w[f]
        for i in range(len(r)):
            if sh[i] >= 0: y = Y[sh[i], f]; a += b * y; c += d * y
            if sr[i] != 0: b += a * sr[i]; d += c * sr[i]
            if l[i] > 0:
                iv = 1 / (r[i] * np.sqrt(RHO * wf / ETA)); Z = RHO * C / (np.pi * r[i] ** 2) * (1 + .369 * iv - 1j * .369 * iv)
                e = np.exp((wf / C) * (1.045 * iv + 1j * (1 + 1.045 * iv)) * l[i]); ie = 1 / e; ch = .5 * (e + ie); s = .5 * (e - ie)
                t = s / Z; u = s * Z; a, b, c, d = a * ch + b * t, a * u + b * ch, c * ch + d * t, c * u + d * ch
        o[0, f] = a; o[1, f] = b; o[2, f] = c; o[3, f] = d
    return o


class Ops:
    """list of pieces for _chain (cone = stepped cylinders of <= DX, same scheme as acoustics.cone)."""
    DX = .012
    def __init__(s): s.r, s.l, s.sh, s.sr, s.Y = [], [], [], [], []
    def cyl(s, a, L): s.r.append(a); s.l.append(L); s.sh.append(-1); s.sr.append(0.); return s
    def cone(s, a, b, L, n=None):
        n = n or max(1, int(np.ceil(L / s.DX)))
        for i in range(n): s.cyl(a + (b - a) * (i + .5) / n, L / n)
        return s
    def shunt(s, Y): s.Y.append(Y); s.r.append(1.); s.l.append(0.); s.sh.append(len(s.Y) - 1); s.sr.append(0.); return s
    def series(s, R): s.r.append(1.); s.l.append(0.); s.sh.append(-1); s.sr.append(R); return s
    def tube(s, d, L):                     # opt_c08_lowres.tube
        a = d * .0005; s.cone(1.5 * a, a, .75 * d * .001, 4).cyl(a, L * .001).cone(a, 1.6 * a, 3.43 * d * .001, 8)
        return s.series((C8.K_IN + C8.K_OUT) * A.RHO * C8.FLOW / (np.pi * a * a) ** 2)
    def run(s, w):
        Y = np.array(s.Y, complex) if s.Y else np.zeros((1, len(w)), complex)
        return _chain(w, np.array(s.r, float), np.array(s.l, float), np.array(s.sh), Y, np.array(s.sr, float), A.RHO, A.C, A.ETA)


def evaluate(m, p):
    w = np.asarray(m.w, float); a = radii(p) * 1e-3; n = len(a); L = p["L_mm"] * 1e-3; xs = np.linspace(0, L, n)
    ax = 1.6 * p["out_d_mm"] * 5e-4; v = Ops().tube(p["vent_d_mm"], p["vent_L_mm"]); ch = lambda cc: v.cyl(.025, cc * 1e-6 / (np.pi * .025 ** 2))
    ch(p["muff_cc"]); v.tube(p["conn_d_mm"], p["conn_L_mm"]); ch(p["muff2_cc"]); v.tube(p["out_d_mm"], p["out_L_mm"]).cyl(ax, .6 * ax)
    V = v.run(w); zr = A.z_rad(w, ax); den = V[2] * zr + V[3]; Yv = den / (V[0] * zr + V[1])
    Rb = max(p["box_d_mm"] * 5e-4, a[-1] * 1.05); mass = 1j * w * A.RHO * .6 * a[-1] * (1 - a[-1] / Rb) / (np.pi * a[-1] ** 2)
    Rx = p["box_d_mm"] * 5e-4; Lb = p["box_L_mm"] * 1e-3; ab = Ops()
    for i in range(tv.NS): ab.cyl(Rx, Lb / (tv.NS + 1)).series(p[f"r{i+1}"] * A.RHO * A.C / (np.pi * Rx * Rx))
    ab = ab.cyl(Rx, Lb / (tv.NS + 1)).run(w); Yab = ab[2] / ab[0]
    vx = min(p.get("vx", 1.0), 1.0); end_vent = vx > .995; ev = []
    for x, l, d in branches(p): b = Ops().cyl(d * 5e-4, l * 1e-3).run(w); ev.append((x * L, b[2] / b[0], False))
    if not end_vent: ev.append((vx * L, Yv, True))
    ev.sort(key=lambda t: t[0]); g = A.MP_SPEC
    up = Ops().cyl(g["cup_r"], g["cup_L"]).cone(g["cup_r"], g["throat_r"], g["cone_L"], 6).cyl(g["throat_r"], g["throat_L"]).cone(g["throat_r"], g["bb_exit_r"], g["bb_L"], 60)
    dn = None; cur = up; k = 0
    for i in range(n - 1):
        x, x1 = xs[i], xs[i + 1]; r = lambda s: a[i] + (a[i + 1] - a[i]) * (s - xs[i]) / (x1 - xs[i])
        while k < len(ev) and ev[k][0] <= x1:
            xb = ev[k][0]
            if xb > x: cur.cone(r(x), r(xb), xb - x)
            cur.shunt(ev[k][1]); x = xb
            if ev[k][2]: dn = Ops(); cur = dn
            k += 1
        if x1 > x: cur.cone(r(x), r(x1), x1 - x)
    Yend = Yab + (Yv if end_vent else 0); Zend = mass + 1 / Yend
    if dn is not None: D = dn.run(w); Zv = (D[0] * Zend + D[1]) / (D[2] * Zend + D[3]); drop = 1.
    else: Zv = Zend; drop = (1 / Yend) / Zend
    T = up.run(w); nz = T[0] * Zv + T[1]; z = nz / (T[2] * Zv + T[3])
    return z, abs(Zv / nz * drop * Yv / den * z)       # Z_in, |u_out / u_in| as tv.evaluate


def dc(p, q):
    a = radii(p) * 1e-3; n = len(a); xs = np.linspace(0, 1, n); vx = min(p.get("vx", 1.0), 1.0); L = p["L_mm"] * 1e-3
    s = (np.arange(120) + .5) / 120 * vx; r = np.interp(s, xs, a); dy = lambda r: A.RHO * (q / np.pi / r ** 2) ** 2 / 2
    runs = int(p.get("runs", 7)); sb = np.arange(1, runs) / runs; sb = sb[sb < vx]
    return float(RC.friction(q, r, np.full(120, L * vx / 120)) + K_IN * dy(a[0]) + K_BEND * np.sum(dy(np.interp(sb, xs, a))) + K_OUT * dy(np.interp(vx, xs, a))) + tv.dc_vent(p, q)


@functools.lru_cache(None)
def trumpet(q):
    d = lambda r: A.RHO * (q / np.pi / r ** 2) ** 2 / 2
    return RC.mp(q), RC.trumpet(q) + K_IN * d(.0046) + 2 * K_TR * d(.00585)


def dc_ratio(p):
    return max((trumpet(q)[0] + dc(p, q)) / sum(trumpet(q)) for q in QS)


def run_radii(p):
    a = radii(p); n = int(p.get("runs", 7)); x = np.linspace(0, 1, len(a)); return np.array([np.interp(np.linspace(k / n, (k + 1) / n, 30), x, a).max() for k in range(n)])


def exhaust_cc(p):
    """volume the free segment must hold: chambers (net) + tubes with walls + 4 partitions of 1.5 mm + branches (cc)."""
    t = lambda d, l: np.pi * (d / 2 + WALL) ** 2 * l * 1e-3; bell = lambda d: np.pi * (1.6 * d / 2) ** 2 * 3.43 * d * .35e-3
    v = p["muff_cc"] + p["muff2_cc"] + np.pi * p["box_d_mm"] ** 2 / 4 * p["box_L_mm"] * 1e-3
    v += sum(t(p[k + "_d_mm"], p[k + "_L_mm"]) + bell(p[k + "_d_mm"]) for k in ("vent", "conn", "out"))
    return float(v + sum(t(d, l) for _, l, d in branches(p)) + 4 * WALL * 1.3)


def occupancy(p):
    """cc by which the exhaust overfills the free segment (<= 0 fits).  Segment = free cross-section minus ~72 cc of
    voids between the runs (from tv2_layout.solve on four designs: 61-71 cc)."""
    r = run_radii(p); h = H_OUT - 2 * WALL
    return exhaust_cc(p) - (np.pi * (D_OUT / 2 - WALL) ** 2 - np.pi * np.sum((r + WALL / 2) ** 2)) * h * 1e-3 + 72


def run_need(p):
    """bore length that n straight runs offer (neighbours share a wall: bend radius = bore radius + W/2) minus L_mm."""
    am = float(np.max(radii(p))); Rb = am + WALL / 2; n = int(p.get("runs", 7)); h = H_OUT - 2 * WALL - 2 * (Rb + am)
    return n * h + (n - 1) * np.pi * Rb + (Rb + am) * 2 - REC - p["L_mm"]


def load(r):
    p = dict(r["tv"]); return (lambda m: evaluate(m, p)), (lambda q: dc(p, q))
