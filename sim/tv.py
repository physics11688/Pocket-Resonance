"""Plan T (owner 2026-12-22: 「トローヴァの高性能バージョンを作るイメージで進めよう」,
size target ~ a 350 ml bottle).

Idea (own geometry; only the public principle of short tube + side branches is
borrowed, no Yamaha dimensions are known or used): a SHORT main bore (~0.3-0.45 m)
whose lowest resonance is already written C4 (quarter-wave-like: lips closed,
far end open into a small cavity), with closed side branches that add the
missing resonances so that partials 2..6, 8 of 116.5 Hz line up like the
trumpet's.  The trumpet's pedal (~85 Hz) is not reproduced (not used in playing).
For quietness the far end opens into a small closed absorbing cavity (screens,
no foam) and the breath leaves through a vent -> 2 muffler chambers -> outlet,
the same quiet path as plan A (bellbox.py).  Computed, 1D, not measured.
Design dict: {"model": "tv", "tv": {...}}."""
import os, sys, json, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import acoustics as A
import opt_c08_lowres as C8

NA = 7          # main-bore radius control points (cone pieces between them)
NB = int(os.environ.get("TV_NB", 3))   # closed side branches
NS = 3          # screens in the end cavity
DEFAULT = dict(L_mm=360.0, **{f"a{i}": 5.5 for i in range(NA)},
               **{k: v for i in range(NB) for k, v in ((f"b{i}x", (i + 1) / (NB + 1)), (f"b{i}L", 60.0), (f"b{i}d", 8.0))},
               box_d_mm=56.0, box_L_mm=40.0, **{f"r{i+1}": 0.5 for i in range(NS)},
               vent_d_mm=8.0, vent_L_mm=30.0, muff_cc=60.0, conn_d_mm=8.0, conn_L_mm=30.0, muff2_cc=60.0,
               out_d_mm=8.0, out_L_mm=40.0)
WALL = 1.5   # mm, printed tube wall (volume estimate)


def _bore_pieces(w, p):
    """main bore after the mouthpiece as NA-1 cones; returns list of
    (start_m, end_m, matrix) so branches can be inserted at positions."""
    L = p["L_mm"] * 1e-3; xs = np.linspace(0, L, NA)
    return [(xs[i], xs[i + 1], p[f"a{i}"] * 1e-3, p[f"a{i+1}"] * 1e-3) for i in range(NA - 1)]


_MP = {}


def _nb(p):
    return sum(1 for k in p if re.fullmatch(r"b\d+x", k))


def branch_Y(w, d_mm, L_mm):
    T = A.cyl(w, d_mm * 5e-4, L_mm * 1e-3)
    return T[1, 0] / T[0, 0]                 # closed far end


def bore(w, p):
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    br = sorted((p[f"b{i}x"] * p["L_mm"] * 1e-3, p[f"b{i}L"], p[f"b{i}d"]) for i in range(_nb(p)))
    key = (len(w), float(w[0]), float(w[-1]))
    if key not in _MP: _MP[key] = A.mouthpiece(w)
    mats = [_MP[key]]; k = 0
    for x0, x1, a0, a1 in _bore_pieces(w, p):
        x = x0
        while k < len(br) and br[k][0] <= x1:
            xb = br[k][0]; ab = a0 + (a1 - a0) * (xb - x0) / (x1 - x0)
            if xb > x: mats.append(A.cone(w, a0 + (a1 - a0) * (x - x0) / (x1 - x0), ab, xb - x, n=3))
            mats.append(np.array([[one, zero], [branch_Y(w, br[k][2], br[k][1]), one]])); x = xb; k += 1
        if x1 > x: mats.append(A.cone(w, a0 + (a1 - a0) * (x - x0) / (x1 - x0), a1, x1 - x, n=3))
    return A.chain(mats), p[f"a{NA-1}"] * 1e-3


def absorber_Y(w, p):
    Rb = p["box_d_mm"] * 5e-4; S = np.pi * Rb * Rb; L = p["box_L_mm"] * 1e-3; mats = []
    for i in range(NS):
        mats += [A.cyl(w, Rb, L / (NS + 1)), A.series_R(p[f"r{i+1}"] * A.RHO * A.C / S)]
    T = A.chain(mats + [A.cyl(w, Rb, L / (NS + 1))])
    return T[1, 0] / T[0, 0]


_VC = {}


def vent_chain(w, p):
    key = (len(w), float(w[0]), float(w[-1])) + tuple(p[k] for k in ("vent_d_mm", "vent_L_mm", "muff_cc", "conn_d_mm", "conn_L_mm", "muff2_cc", "out_d_mm", "out_L_mm"))
    if key not in _VC:
        if len(_VC) > 64: _VC.clear()
        _VC[key] = _vent_chain(w, p)
    return _VC[key]


def _vent_chain(w, p):
    return A.chain([C8.tube(w, p["vent_d_mm"], p["vent_L_mm"]), C8.E.chamber(w, p["muff_cc"], 25.0),
                    C8.tube(w, p["conn_d_mm"], p["conn_L_mm"]), C8.E.chamber(w, p["muff2_cc"], 25.0),
                    C8.tube(w, p["out_d_mm"], p["out_L_mm"])])


def evaluate(m, p):
    w = m.w; T, a = bore(w, p); Rb = max(p["box_d_mm"] * 5e-4, a * 1.05)
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    mass = np.array([[one, 1j * w * A.RHO * 0.6 * a * (1 - a / Rb) / (np.pi * a * a)], [zero, one]])
    shunt = np.array([[one, zero], [absorber_Y(w, p), one]])
    a_exit = 1.6 * p["out_d_mm"] * 5e-4
    full = A.chain([T, mass, shunt, vent_chain(w, p), A.cyl(w, a_exit, .6 * a_exit)])
    z, u = A.zin_and_uout(full, A.z_rad(w, a_exit))
    return z, abs(u * z)


def volume_cc(p):
    """packing estimate of the part after the mouthpiece receiver: tubes as
    square-packed prisms of their outer diameter (+15 % for bends), cavity and
    mufflers with 1.5 mm walls (+15 %).  Geometry estimate only."""
    t = sum(((2 * p[f"a{i}"] + 2 * WALL) ** 2) for i in range(NA)) / NA * p["L_mm"]
    t += sum((p[f"b{i}d"] + 2 * WALL) ** 2 * p[f"b{i}L"] for i in range(_nb(p)))
    t += sum((p[k] + 2 * WALL) ** 2 * p[l] for k, l in (("vent_d_mm", "vent_L_mm"), ("conn_d_mm", "conn_L_mm"), ("out_d_mm", "out_L_mm")))
    box = np.pi * (p["box_d_mm"] / 2 + WALL) ** 2 * (p["box_L_mm"] + 2 * WALL)
    return float(1.15 * t * 1e-3 + 1.15 * (box * 1e-3 + p["muff_cc"] + p["muff2_cc"]))


BUNDLE_N = int(os.environ.get("BUNDLE_N", 0))      # >0: main bore laid out as N straight runs (pack_tv --bundle)
BEND_K = float(os.environ.get("BEND_K", 0.3))      # minor-loss coefficient per 180-degree U-bend (estimate, not measured)


def dc_bend(p, q):
    """Static loss of the N-1 U-bends of the bundle layout, K * rho v^2 / 2 at each bend (estimate).
    The trumpet reference (review/resistance_check.trumpet) has no bend losses either, so this is conservative."""
    if BUNDLE_N < 2: return 0.0
    L = p["L_mm"]; xs = np.linspace(0, L, NA); a = np.array([p[f"a{i}"] for i in range(NA)]) * 1e-3
    r = np.interp(np.arange(1, BUNDLE_N) * L / BUNDLE_N, xs, a); v = q / (np.pi * r ** 2)
    return float(np.sum(BEND_K * A.RHO * v ** 2 / 2))


def dc_bore(p, q):
    _c = os.getcwd(); os.chdir(os.path.join(HERE, "review")); import resistance_check as RC; os.chdir(_c)
    s = 0.0
    for x0, x1, a0, a1 in _bore_pieces(None, p):
        r, dl = RC.taper(a0, a1, x1 - x0, 40); s += RC.friction(q, r, dl)
    return s + dc_bend(p, q)


def dc_vent(p, q):
    def drop(d, l):
        s = np.pi * (d * .0005) ** 2; v = q / s; re = A.RHO * v * d * .001 / A.ETA
        return (C8.O._darcy(re, 0.) * (l + .75 * d) / d + (C8.K_IN + C8.K_OUT)) * A.RHO * v * v / 2
    return drop(p["vent_d_mm"], p["vent_L_mm"]) + drop(p["conn_d_mm"], p["conn_L_mm"]) + drop(p["out_d_mm"], p["out_L_mm"])


def load(r):
    p = {k: v for k, v in DEFAULT.items() if not re.fullmatch(r"b\d+[xLd]", k)}; p.update(r.get("tv", {}))
    return (lambda m: evaluate(m, p)), (lambda q: dc_bore(p, q) + dc_vent(p, q))
