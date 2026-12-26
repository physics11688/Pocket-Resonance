"""Plan T, bundle version (tv2): same acoustics as tv.py, but
 - any number of bore radius points a0..aN (uniform along L_mm), any number of closed branches,
 - the breath may leave through a side vent at position vx (fraction of L_mm; 1 = at the end cavity, as tv.py),
 - static loss calibrated on 3D laminar CFD of the whole air column (cfd/path_dc.py), bends included for BOTH
   the device (runs-1 U-bends) and the trumpet (2 U-bends, valves ignored),
 - occupancy of a bottle-sized body (66 x 160 mm, walls 1.5 mm shared between neighbours).
Computed (1D acoustics + CFD-calibrated loss), not measured.  Design dict: {"model": "tv2", "tv": {...}}."""
import json, os, sys, re, functools
import numpy as np, numba
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import acoustics as A, tv, opt_c08_lowres as C8
_c = os.getcwd(); os.chdir(os.path.join(HERE, "review")); import resistance_check as RC; os.chdir(_c)
WALL = float(os.environ.get("WALL", 1.3)); D_OUT, H_OUT, REC = 66.0, float(os.environ.get("H_OUT", 164)), 24.0   # body outside; REC: mouthpiece receiver sunk into run 1
K_BEND, K_IN, K_EX, K_OUT = 1.90, 0.02, 0.39, 1.3   # fits to 3D laminar CFD columns (results/cfd_columns.json): per U-bend on the real 3D path / inlet / re-expansion / jet at the bore end
QS = np.arange(1, 6) * 1e-4


def radii(p):
    n = 1 + max(int(k[1:]) for k in p if re.fullmatch(r"a\d+", k)); return np.array([p[f"a{i}"] for i in range(n)])


def branches(p):
    return sorted((p[f"b{i}x"], p[f"b{i}L"], p[f"b{i}d"]) for i in range(tv._nb(p)))


@numba.njit(cache=True, fastmath=True)
def _chain(w, r, l, sh, Y, sr, sm, RHO, C, ETA):
    """product of 2x2 matrices: for each piece i: shunt admittance Y[sh[i]] (if sh>=0), series resistance sr[i]
    (if >0), then lossy cylinder r[i], l[i] (if l>0) with its inertance divided by sm[i]**2 (U-bends)."""
    n = len(w); o = np.empty((4, n), np.complex128)
    for f in range(n):
        a, b, c, d = 1 + 0j, 0j, 0j, 1 + 0j; wf = w[f]
        for i in range(len(r)):
            if sh[i] >= 0: y = Y[sh[i], f]; a += b * y; c += d * y
            if sr[i] != 0: b += a * sr[i]; d += c * sr[i]
            if l[i] > 0:
                iv = 1 / (r[i] * np.sqrt(RHO * wf / ETA)); Z = RHO * C / (np.pi * r[i] ** 2) / sm[i] * (1 + .369 * iv - 1j * .369 * iv)
                e = np.exp((wf / C) * (1.045 * iv + 1j * (1 + 1.045 * iv)) * l[i] / sm[i]); ie = 1 / e; ch = .5 * (e + ie); s = .5 * (e - ie)
                t = s / Z; u = s * Z; a, b, c, d = a * ch + b * t, a * u + b * ch, c * ch + d * t, c * u + d * ch
        o[0, f] = a; o[1, f] = b; o[2, f] = c; o[3, f] = d
    return o


class Ops:
    """list of pieces for _chain (cone = stepped cylinders of <= DX, same scheme as acoustics.cone)."""
    DX = .012
    def __init__(s): s.r, s.l, s.sh, s.sr, s.Y, s.m = [], [], [], [], [], []
    def cyl(s, a, L): s.r.append(a); s.l.append(L); s.sh.append(-1); s.sr.append(0.); s.m.append(1.); return s
    def cone(s, a, b, L, n=None):
        n = n or max(1, int(np.ceil(L / s.DX)))
        for i in range(n): s.cyl(a + (b - a) * (i + .5) / n, L / n)
        return s
    def shunt(s, Y): s.Y.append(Y); s.m.append(1.); s.r.append(1.); s.l.append(0.); s.sh.append(len(s.Y) - 1); s.sr.append(0.); return s
    def series(s, R): s.m.append(1.); s.r.append(1.); s.l.append(0.); s.sh.append(-1); s.sr.append(R); return s
    def tube(s, d, L):                     # opt_c08_lowres.tube
        a = d * .0005; s.cone(1.5 * a, a, .75 * d * .001, 4).cyl(a, L * .001).cone(a, 1.6 * a, 3.43 * d * .001, 8)
        return s.series((C8.K_IN + C8.K_OUT) * A.RHO * C8.FLOW / (np.pi * a * a) ** 2)
    def run(s, w):
        Y = np.array(s.Y, complex) if s.Y else np.zeros((1, len(w)), complex)
        return _chain(w, np.array(s.r, float), np.array(s.l, float), np.array(s.sh), Y, np.array(s.sr, float), np.array(s.m), A.RHO, A.C, A.ETA)


def bend_spans(p):
    """[(start, end, R)] of the U-bends along the bore (mm) in the nominal layout: receiver sunk into run 1, neighbours
    1.5 mm apart (+0.4 mm slack for 3D clearance), every bend against the top or bottom skin.  p["bends"] overrides."""
    if "bends" in p: return [tuple(b) for b in p["bends"]]
    a = radii(p); n = int(p.get("runs", 7)); L = p["L_mm"]; x = np.linspace(0, L, len(a)); out = []; s = 0.; z = H_OUT - REC
    for k in range(n - 1):
        g = s + (z if k % 2 == 0 else H_OUT - z) - 20; r = np.interp(g, x, a); R = np.interp((k + 1) / n * L, x, a) + WALL / 2 + .4
        zb = WALL + r + R if k % 2 == 0 else H_OUT - WALL - r - R; s += abs(zb - z); out.append((s, s + np.pi * R, R)); s += np.pi * R; z = zb
    return out


def bend_m(p, L):
    """callable (s0, s1, r) in m -> sqrt(inertance reduction g) averaged over the piece; g = 2(R/r)^2(1 - sqrt(1 - (r/R)^2)),
    within 2 cents of 3D FEM on the real centre line (tv2_bend_fem.py)."""
    sp = [(a * 1e-3, b * 1e-3, R * 1e-3) for a, b, R in bend_spans(p)] if p.get("runs", 7) > 1 else []
    def f(s0, s1, r):
        for a, b, R in sp:
            o = min(b, s1) - max(a, s0)
            if o > 0: q = min(r / R, .999) ** 2; g = 2 / q * (1 - np.sqrt(1 - q)); return np.sqrt(1 + (g - 1) * o / (s1 - s0))
        return 1.
    return f


def c0_side(p):
    """extra t1 length (mm) for the sideways flow from the bore end to t1 through the layer c0 of height h: source and sink
    at distance d in a half-open layer, S 2 ln(d/a) / (pi h).  Nominal d: t1 touching the last run."""
    d1 = p["t1_d"]; h = p.get("c0_h", c0_height(p)); a8 = float(radii(p)[-1]); d = p.get("c0_d", a8 + d1 / 2 + WALL + .3); return np.pi * d1 ** 2 / 4 * 2 * np.log(d / np.sqrt(a8 * d1 / 2)) / (np.pi * h)


def c1_line(p):
    """(floor, top, t1 mouth, t2 mouth) heights in mm of the long chamber c1; p["c1_z"] = as built."""
    if "c1_z" in p: return p["c1_z"]
    zt = H_OUT - 2 * WALL - c0_height(p); z1 = zt + WALL - p["t1_L"]; z2 = max(H_OUT - WALL - WALL - p["t2_L"], 6.); return (WALL, zt, z1, min(z2, z1 - 5.)) if p.get("c1_line", 0) else None


TPL = json.load(open(os.environ["TPL"])) if os.environ.get("TPL") else None


def template(p):
    """search mode: chambers of a real layout (TPL = file with c0_port, c1_port, c0_cc, c1_cc), modes scaled to the wanted volume."""
    o = {}
    for k in ("c0", "c1"): q = TPL[k + "_port"]; o[k + "_port"] = dict(q, f=(np.array(q["f"]) * np.sqrt(TPL[k + "_cc"] / p[k + "_cc"])).tolist())
    return o


def leak(w, d):
    """admittance of a plugged drain: recess volume d["cc"], plus a leak: slit of gap d["gap_mm"] around the plug (radius 2 mm,
    length d["len_mm"]) or an open round hole d["open_mm"] of that length."""
    Y = 1j * w * d.get("cc", 0.) * 1e-6 / (A.RHO * A.C ** 2); l = d.get("len_mm", 10.) * 1e-3
    if d.get("gap_mm"): g = d["gap_mm"] * 1e-3; b = 2 * np.pi * 2e-3; Y = Y + 1 / (12 * A.ETA * l / (b * g ** 3) + 1j * w * 1.2 * A.RHO * l / (b * g))
    if d.get("open_mm"): a = d["open_mm"] * 5e-4; Y = Y + 1 / (8 * A.ETA * l / (np.pi * a ** 4) + 1j * w * A.RHO * (l + 1.5 * a) / (np.pi * a * a) * 1.1)
    return Y


def evaluate(m, p):
    w = np.asarray(m.w, float); a = radii(p) * 1e-3; n = len(a); L = p["L_mm"] * 1e-3; xs = np.linspace(0, L, n)
    if "c0_cc" in p:
        d1c = p.get("drain_c1"); tb, cc = tubes(p); v = Ops(); lump = lambda c: v.cyl(.02, c * 1e-6 / (np.pi * .02 ** 2)); g1 = c1_line(p); res = lambda t: sum(K_PL) * A.RHO * C8.FLOW / (np.pi * t * t) ** 2
        if "c0_port" not in p and TPL: p = dict(p, **template(p))
        if "c0_port" in p:             # chambers solved in 3D on the printable solid (tv2_ports.py)
            from tv2_ports import abcd
            mul = lambda a, b: np.array([a[0] * b[0] + a[1] * b[2], a[0] * b[1] + a[1] * b[3], a[2] * b[0] + a[3] * b[2], a[2] * b[1] + a[3] * b[3]])
            (d1, l1), (d2, l2) = tb; t = d2 * 5e-4; V = mul(mul(mul(abcd(p["c0_port"], w, A.RHO, A.C), Ops().cyl(d1 * 5e-4, l1 * 1e-3).series(res(d1 * 5e-4)).run(w)), (lambda Q: Q if d1c is None else mul(Q, np.array([np.ones_like(w) + 0j, np.zeros_like(w) + 0j, leak(w, d1c), np.ones_like(w) + 0j])))(abcd(p["c1_port"], w, A.RHO, A.C))), Ops().cyl(t, l2 * 1e-3 + .55 * t).series(res(t)).run(w))
            return _bore(m, p, w, V, A.z_rad(w, t))
        lump(cc[0])
        for i, (d, l) in enumerate(tb):
            t = d * 5e-4; v.cyl(t, (l + (c0_side(p) if i == 0 else 0)) * 1e-3 + (1.1 if i < len(tb) - 1 else .55) * t).series(sum(K_PL) * A.RHO * C8.FLOW / (np.pi * t * t) ** 2)   # end corrections 0.55 a into a chamber
            if i == 0 and g1:          # c1 as a vertical duct: t1 enters at z1, t2 leaves at z2, closed stubs beyond
                zf, zt, z1, z2 = g1; rc = np.sqrt(cc[1] * 1e-6 / (np.pi * (zt - zf) * 1e-3)); stub = lambda L: (lambda b: b[2] / b[0])(Ops().cyl(rc, L * 1e-3).run(w))
                if zt - z1 > .5: v.shunt(stub(zt - z1))
                v.cyl(rc, (z1 - z2) * 1e-3)
                if z2 - zf > .5: v.shunt(stub(z2 - zf))
            elif i < len(tb) - 1: lump(cc[i + 1])
        ax = t; V = v.run(w); return _bore(m, p, w, V, A.z_rad(w, ax))
    ax = 1.6 * p["out_d_mm"] * 5e-4; v = Ops().tube(p["vent_d_mm"], p["vent_L_mm"]); ch = lambda cc: v.cyl(.025, cc * 1e-6 / (np.pi * .025 ** 2))
    ch(p["muff_cc"]); v.tube(p["conn_d_mm"], p["conn_L_mm"]); ch(p["muff2_cc"]); v.tube(p["out_d_mm"], p["out_L_mm"]).cyl(ax, .6 * ax)
    return _bore(m, p, w, v.run(w), A.z_rad(w, ax))


def _bore(m, p, w, V, zr):
    """bore + branches loaded by the exhaust chain V (2x2, bore side first) radiating into zr."""
    a = radii(p) * 1e-3; n = len(a); L = p["L_mm"] * 1e-3; xs = np.linspace(0, L, n); plain = "c0_cc" in p
    den = V[2] * zr + V[3]; Yv = den / (V[0] * zr + V[1])
    Rb = .0175 if plain else max(p["box_d_mm"] * 5e-4, a[-1] * 1.05); mass = 0. if "c0_port" in p else 1j * w * A.RHO * .6 * a[-1] * (1 - a[-1] / Rb) / (np.pi * a[-1] ** 2)
    if plain: Yab = 0.
    else:
        Rx = p["box_d_mm"] * 5e-4; Lb = p["box_L_mm"] * 1e-3; ab = Ops()
        for i in range(tv.NS): ab.cyl(Rx, Lb / (tv.NS + 1)).series(p[f"r{i+1}"] * A.RHO * A.C / (np.pi * Rx * Rx))
        ab = ab.cyl(Rx, Lb / (tv.NS + 1)).run(w); Yab = ab[2] / ab[0]
    vx = min(p.get("vx", 1.0), 1.0); end_vent = vx > .995; ev = []
    for x, l, d in branches(p): b = Ops().cyl(d * 5e-4, l * 1e-3).run(w); ev.append((x * L, b[2] / b[0], False))
    if "drain_bore" in p: ev.append((p["drain_bore"]["s_mm"] * 1e-3, leak(w, p["drain_bore"]), False))
    if not end_vent: ev.append((vx * L, Yv, True))
    ev.sort(key=lambda t: t[0]); g = A.MP_SPEC
    up = Ops().cyl(g["cup_r"], g["cup_L"]).cone(g["cup_r"], g["throat_r"], g["cone_L"], 6).cyl(g["throat_r"], g["throat_L"]).cone(g["throat_r"], g["bb_exit_r"], g["bb_L"], 60)
    dn = None; cur = up; k = 0; bm = bend_m(p, L)
    def cone(o, a1, a2, s0, s1):
        n0 = len(o.r); o.cone(a1, a2, s1 - s0); h = (s1 - s0) / (len(o.r) - n0)
        for q in range(n0, len(o.r)): o.m[q] = bm(s0 + (q - n0) * h, s0 + (q - n0 + 1) * h, o.r[q])
    for i in range(n - 1):
        x, x1 = xs[i], xs[i + 1]; r = lambda s: a[i] + (a[i + 1] - a[i]) * (s - xs[i]) / (x1 - xs[i])
        while k < len(ev) and ev[k][0] <= x1:
            xb = ev[k][0]
            if xb > x: cone(cur, r(x), r(xb), x, xb)
            cur.shunt(ev[k][1]); x = xb
            if ev[k][2]: dn = Ops(); cur = dn
            k += 1
        if x1 > x: cone(cur, r(x), r(x1), x, x1)
    Yend = Yab + (Yv if end_vent else 0); Zend = mass + 1 / Yend
    if dn is not None: D = dn.run(w); Zv = (D[0] * Zend + D[1]) / (D[2] * Zend + D[3]); drop = 1.
    else: Zv = Zend; drop = (1 / Yend) / Zend
    T = up.run(w); nz = T[0] * Zv + T[1]; z = nz / (T[2] * Zv + T[3])
    return z, abs(Zv / nz * drop * Yv / den * z)       # Z_in, |u_out / u_in| as tv.evaluate


def dc(p, q):
    a = radii(p) * 1e-3; n = len(a); xs = np.linspace(0, 1, n); vx = min(p.get("vx", 1.0), 1.0); L = p["L_mm"] * 1e-3
    s = (np.arange(200) + .5) / 200 * vx; r = np.interp(s, xs, a); dy = lambda r: A.RHO * (q / np.pi / r ** 2) ** 2 / 2
    sb = [np.mean(dy(np.interp(np.linspace(u, v, 7) / p["L_mm"], xs, a))) for u, v, _ in bend_spans(p) if v / p["L_mm"] <= vx + 1e-9]
    ex = np.sum(np.maximum(0, -np.diff(dy(np.interp(np.linspace(0, vx, 200), xs, a)))))
    return float(RC.friction(q, r, np.full(200, L * vx / 200)) + K_IN * dy(a[0]) + K_EX * ex + K_BEND * sum(sb) + K_OUT * dy(np.interp(vx, xs, a))) + (dc_tubes(p, q) if "c0_cc" in p else tv.dc_vent(p, q))


@functools.lru_cache(None)
def trumpet(q):
    d = lambda r: A.RHO * (q / np.pi / r ** 2) ** 2 / 2
    return RC.mp(q), RC.trumpet(q) + .54 * d(.0046) + 2 * 1.35 * d(.00585)   # CFD: 6.7 Pa at 0.1 L/s, 33.8 Pa at 0.3 L/s


def dc_ratio(p):
    return max((trumpet(q)[0] + dc(p, q)) / sum(trumpet(q)) for q in QS)


def run_radii(p):
    a = radii(p); n = int(p.get("runs", 7)); x = np.linspace(0, 1, len(a)); return np.array([np.interp(np.linspace(k / n, (k + 1) / n, 30), x, a).max() for k in range(n)])


C0X = 8.0                  # mm of extra t1 length: sideways flow through the thin layer c0 (fit to full 3D FEM, tv2_full_fem.py)
K_PL = (.15, 1.0)          # plain exhaust tube: rounded inlet, full loss of the jet at the exit


def tubes(p):
    """plain-tube exhaust: [(d, L), ...] and chambers [c0, c1, ...]: bore -> c0 -> t1 -> c1 -> t2 (-> c2 -> t3) -> outside."""
    n = max(int(k[1:-2]) for k in p if re.fullmatch(r"t\d_d", k)); return [(p[f"t{i}_d"], p[f"t{i}_L"]) for i in range(1, n + 1)], [p[f"c{i}_cc"] for i in range(n)]


def dc_tubes(p, q):
    o = 0.
    for d, l in tubes(p)[0]: v = q / (np.pi * (d * 5e-4) ** 2); re_ = A.RHO * v * d * 1e-3 / A.ETA; o += (C8.O._darcy(re_, 0.) * l / d + sum(K_PL)) * A.RHO * v * v / 2
    o += p.get("c1_loss", 0.) * A.RHO * v * v / 2      # narrowest place on the way through c1 (potential flow, tv2_ports.py), its dynamic pressure fully lost
    return o


def exhaust_cc(p):
    if "c0_cc" in p:           # true volumes: chambers + tubes with walls + partitions + branches
        t = lambda d, l: np.pi * (d / 2 + WALL) ** 2 * l * 1e-3; tb, ch = tubes(p)
        return float(sum(ch) + sum(t(d, l) for d, l in tb) + sum(t(d, l + 5) for _, l, d in branches(p)) + len(tb) * WALL * 1.3)
    return exhaust_old(p)


def exhaust_old(p):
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
    """mm of room left between the end of the bore and the bottom (or top) skin in the nominal layout (>= 0 fits)."""
    a = radii(p); n = int(p.get("runs", 7)); e, R = bend_spans(p)[-1][1:]; r = np.interp((n - 1) / n, np.linspace(0, 1, len(a)), a)
    return float(e + H_OUT - 2 * WALL - R - r - (c0_height(p) if "c0_cc" in p else a[-1]) - p["L_mm"])


A_C0 = 0.95      # free cross-section of the layer above the end of the last run, cc per mm (cad/cad_tv2.py)


def c0_height(p):
    """the bore ends flush with the partition and opens into c0, a layer of this height (mm) under the end skin."""
    return p["c0_cc"] / A_C0


def load(r):
    p = dict(r["tv"]); return (lambda m: evaluate(m, p)), (lambda q: dc(p, q))
