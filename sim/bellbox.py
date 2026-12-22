"""Plan A (owner 2026-12-21: 「Aでやってみて」): keep a real trumpet bore with a
SMALL bell (Bessel bell cut at mouth diameter mouth_mm, default 80 mm) and let
the mouth open into a WIDE closed box instead of free air.  The box holds an
absorber of N parallel resistive screens (woven mesh, no foam) in front of a
rigid back wall; the breath leaves through a vent near the mouth plane
(vent tube -> muffler chamber -> outlet tube), so no flow passes the screens.
Why (bell_think.py): a bell cut at 80 mm opening into a 3x wider anechoic duct
reproduces the trumpet's resonances (<= 2 cents, Q within ~10 %).
Model: 1D plane waves (the box is wider than the first cross-mode cut-on,
~1.84 c / (pi D) = 850 Hz for D = 240 mm, so 3D is needed later), screens as
series resistances r_i * rho c / S_box, mouth end mass 0.6 a (1 - a/R_box).
Computed only.  Design dict: {"model": "bellbox", "bb": {...}}."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import acoustics as A
import bell_think as BT
import opt_c08_lowres as C8

DEFAULT = dict(mouth_mm=80.0, box_d_mm=240.0, box_L_mm=300.0,
               r1=0.3, r2=0.5, r3=0.8, r4=1.2, r5=2.0,          # screen resistances / (rho c / S_box), front -> back
               vent_d_mm=25.0, vent_L_mm=60.0, muff_cc=300.0, conn_d_mm=20.0, conn_L_mm=80.0, muff2_cc=300.0,
               out_d_mm=20.0, out_L_mm=100.0, tune_L_mm=0.0, back_L_mm=0.0)
# back_L_mm > 0 (2026-12-21, shorter layout): the bell's last back_L_mm reach INTO
# the box; the annulus around the bell (box wall to bell outside, 1.5 mm wall)
# is a closed side cavity at the mouth plane in 1D (3D: bellbox_axi2.py).
NS = 5


_DR = {}   # per-call radius offsets (mm) for 6 equal pieces of leadpipe (2) + cylinder (4): keys d1..d6


def _pipe(w, tune_L_mm):
    """leadpipe cone 4.6->5.85 mm (0.24 m) + cylinder 5.85 mm (0.62 m + tune), each
    split into equal pieces whose radius may be offset by _DR['d1'..'d6'] (mm)."""
    out = []; Lc = 0.62 + tune_L_mm * 1e-3
    for i in range(2):
        a0 = 4.6e-3 + 1.25e-3 * i / 2; a1 = 4.6e-3 + 1.25e-3 * (i + 1) / 2; d = _DR.get(f"d{i+1}", 0.0) * 1e-3
        out.append(A.cone(w, a0 + d, a1 + d, 0.12, n=6))
    for i in range(4):
        out.append(A.cyl(w, 5.85e-3 + _DR.get(f"d{i+3}", 0.0) * 1e-3, Lc / 4))
    return out


def bore(w, mouth_mm, tune_L_mm=0.0):
    """trumpet bore (acoustics.trumpet) with the 0.62 m cylinder changed by
    tune_L_mm and the Bessel bell cut at mouth_mm."""
    mats = [A.mouthpiece(w)] + _pipe(w, tune_L_mm)
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1); B = r1 * x0 ** eps; xs = np.linspace(0, Lb, 301); a = r0
    for i in range(300):
        xm = .5 * (xs[i] + xs[i + 1]); an = B / (x0 + Lb - xm) ** eps
        if an > mouth_mm * 5e-4: break
        a = an; mats.append(A.cyl(w, a, Lb / 300))
    return A.chain(mats), a


def absorber_Y(w, p):
    Rb = p["box_d_mm"] * 5e-4; S = np.pi * Rb * Rb; L = p["box_L_mm"] * 1e-3
    mats = []
    for i in range(NS):          # screens equally spaced, first at L/(NS+1)... last before the wall
        mats += [A.cyl(w, Rb, L / (NS + 1)), A.series_R(p[f"r{i+1}"] * A.RHO * A.C / S)]
    mats += [A.cyl(w, Rb, L / (NS + 1))]
    T = A.chain(mats)
    return T[1, 0] / T[0, 0]     # closed back wall


def back_Y(w, p, a_mouth):
    """closed annular cavity around the bell inside the box, as a closed tube of
    the mean annulus area (bell radius averaged over the overlap)."""
    Rb = p["box_d_mm"] * 5e-4; L = p["back_L_mm"] * 1e-3
    import bellbox_axi as AX
    zb, rb, _, _ = AX.bell_profile(p["mouth_mm"]); rr = rb[zb >= -L].mean() + 1.5e-3
    Seq = np.pi * (Rb ** 2 - rr ** 2); T = A.cyl(w, np.sqrt(Seq / np.pi), L)
    return T[1, 0] / T[0, 0]


def vent_chain(w, p):
    return A.chain([C8.tube(w, p["vent_d_mm"], p["vent_L_mm"]), C8.E.chamber(w, p["muff_cc"], 40.0),
                    C8.tube(w, p["conn_d_mm"], p["conn_L_mm"]), C8.E.chamber(w, p["muff2_cc"], 40.0),
                    C8.tube(w, p["out_d_mm"], p["out_L_mm"])])


_CORR = {}


def _corr(f):
    """BB_CORR=<npz from bellbox_axi.py>: ratio Z3/Z1 of the bell-mouth+box section
    (3D axisymmetric over 1D) at the reference design, applied to the 1D section
    of the design being evaluated (first-order 3D correction; valid near the
    reference geometry only).  Ratio = 1 outside the solved band."""
    fn = os.environ.get("BB_CORR")
    if not fn:
        return None
    if fn not in _CORR:
        d = np.load(fn if os.path.isabs(fn) else os.path.join(HERE, "results", fn)); _CORR[fn] = (d["f"], d["Z3"] / d["Z1"])
    fr, r = _CORR[fn]
    return np.where((f >= fr[0]) & (f <= fr[-1]), np.interp(f, fr, r.real) + 1j * np.interp(f, fr, r.imag), 1.0)


def evaluate(m, p):
    _DR.clear(); _DR.update({k: p[k] for k in ("d1", "d2", "d3", "d4", "d5", "d6") if k in p})
    c = _corr(np.asarray(m.f))
    if c is not None:   # 3D-corrected input impedance; loudness transfer stays 1D
        import bellbox_axi as AX
        z1 = _evaluate1d(m, p)
        z = AX.full_Z(p, np.asarray(m.f), AX.section_Z1(p, np.asarray(m.f)) * c)
        return z, z1[1]
    return _evaluate1d(m, p)


def _evaluate1d(m, p):
    _DR.clear(); _DR.update({k: p[k] for k in ("d1", "d2", "d3", "d4", "d5", "d6") if k in p})
    w = m.w; T, a = bore(w, p["mouth_mm"], p["tune_L_mm"]); Rb = p["box_d_mm"] * 5e-4
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    mass = np.array([[one, 1j * w * A.RHO * 0.6 * a * (1 - a / Rb) / (np.pi * a * a)], [zero, one]])
    Y = absorber_Y(w, p)
    if p.get("back_L_mm", 0) > 0:
        Y = Y + back_Y(w, p, a)
    shunt = np.array([[one, zero], [Y, one]])
    a_exit = 1.6 * p["out_d_mm"] * 5e-4
    full = A.chain([T, mass, shunt, vent_chain(w, p), A.cyl(w, a_exit, .6 * a_exit)])
    z, u = A.zin_and_uout(full, A.z_rad(w, a_exit))
    return z, abs(u * z)


def dc_vent(p, q):
    def drop(d, l):
        s = np.pi * (d * .0005) ** 2; v = q / s; re = A.RHO * v * d * .001 / A.ETA
        return (C8.O._darcy(re, 0.) * (l + .75 * d) / d + (C8.K_IN + C8.K_OUT)) * A.RHO * v * v / 2
    return drop(p["vent_d_mm"], p["vent_L_mm"]) + drop(p["conn_d_mm"], p["conn_L_mm"]) + drop(p["out_d_mm"], p["out_L_mm"])


def load(r):
    p = dict(DEFAULT); p.update(r.get("bb", {}))
    _c = os.getcwd(); os.chdir(os.path.join(HERE, "review")); import resistance_check as RC; os.chdir(_c)
    def dcf(q):
        # radius offsets: scale the pipe part (~60 % of the trumpet bore drop, assumption) by mean (r/r0)^-4.75
        fac = np.mean([((5.85 + p.get(f"d{i}", 0.0)) / 5.85) ** -4.75 for i in range(1, 7)])
        return RC.trumpet(q) * (0.4 + 0.6 * fac) + dc_vent(p, q)
    return (lambda m: evaluate(m, p)), dcf
