"""
1D transfer-matrix acoustic model (visco-thermal losses) for
 - a reference Bb trumpet (approximate bore)
 - the "closed-pipe resonator + inertive bleed + muffler" practice device
All units SI. Time convention e^{+j w t}.
"""
import numpy as np

RHO, C, ETA = 1.18, 346.0, 1.85e-5   # air at ~25C


def _lossy(w, a):
    rv = a * np.sqrt(RHO * w / ETA)
    S = np.pi * a**2
    Zc = RHO * C / S * (1 + 0.369 / rv - 1j * 0.369 / rv)
    G = (w / C) * (1.045 / rv + 1j * (1 + 1.045 / rv))
    return Zc, G


def cyl(w, a, L):
    Zc, G = _lossy(w, a)
    ch, sh = np.cosh(G * L), np.sinh(G * L)
    return np.array([[ch, Zc * sh], [sh / Zc, ch]])


def cone(w, a1, a2, L, n=None):
    n = n or max(2, int(L / 1e-3))
    T = np.eye(2, dtype=complex)
    for i in range(n):
        a = a1 + (a2 - a1) * (i + 0.5) / n
        T = mm(T, cyl(w, a, L / n))
    return T


def series_R(R):
    return np.array([[1, R], [0, 1]], dtype=complex)  # broadcasts in mm()


def z_rad_legacy(w, a):
    """Original v0.1 rational form. Its low-ka real part is 0.626 (ka)^2, not the
    correct 0.25 (ka)^2 (found in the ChatGPT review 2026-12-20). Kept only so
    earlier results stay reproducible; do not use for new work."""
    ka = w / C * a
    Zc = RHO * C / (np.pi * a**2)
    num = 0.25 * ka**2 + 1j * 0.6133 * ka
    return Zc * num / (1 + num)


# "silva" (correct, default since 2026-12-20) or "legacy" (v0.1 results)
RADIATION = "silva"


def z_rad(w, a, flanged=False):
    """Radiation impedance of an open circular pipe end.
    With RADIATION == "legacy" returns z_rad_legacy (to reproduce v0.1 numbers).
    Silva et al. (2009) JSV 322, Eq. 15 (reflection coefficient), conjugated for
    exp(+j w t); same formula as sim/review/physics_review.py. Low-ka limit:
    Re = 0.25 (ka)^2, end correction 0.6133 a (unflanged)."""
    if RADIATION == "legacy":
        return z_rad_legacy(w, a)
    beta, eta = (1.0, 0.8216) if flanged else (0.5, 0.6133)
    alpha, expo = eta / beta, 2 * eta * eta / beta
    ka = w * a / C
    R = -(1 + 1j * ka / alpha) ** (-expo)
    return RHO * C / (np.pi * a**2) * (1 + R) / (1 - R)


def mm(A, B):
    """2x2 matrix product that also works on stacks shaped (2,2,F)."""
    return np.einsum("ij...,jk...->ik...", A, B)


def chain(mats):
    T = np.eye(2, dtype=complex)
    for M in mats:
        T = mm(T, M)
    return T


# ---------------------------------------------------------------- mouthpiece
# Generic mouthpiece (Bach 7C-like, nominal, not a measured part). Geometry in m.
MP_GENERIC = dict(cup_r=8.2e-3, cup_L=3.3e-3, cone_L=6e-3, throat_r=1.825e-3,
                  throat_L=7e-3, bb_exit_r=4.4e-3, bb_L=60e-3)
# Rough variants for sensitivity only (approximate catalogue-like proportions,
# not measurements of any specific product).
MP_VARIANTS = {
    "generic": MP_GENERIC,
    "shallow_small": dict(MP_GENERIC, cup_r=7.9e-3, cup_L=2.6e-3, throat_r=1.75e-3, bb_exit_r=4.3e-3, bb_L=58e-3),
    "deep_large": dict(MP_GENERIC, cup_r=8.4e-3, cup_L=4.0e-3, throat_r=1.9e-3, bb_exit_r=4.5e-3, bb_L=62e-3),
    "open_throat": dict(MP_GENERIC, throat_r=1.95e-3),
    "tight_backbore": dict(MP_GENERIC, bb_exit_r=4.1e-3),
}
MP_SPEC = MP_GENERIC          # module-wide default used by mouthpiece(w)


def mouthpiece(w, spec=None):
    m = spec or MP_SPEC
    return chain([
        cyl(w, m["cup_r"], m["cup_L"]),                          # cup (as cylinder)
        cone(w, m["cup_r"], m["throat_r"], m["cone_L"]),         # cup -> throat
        cyl(w, m["throat_r"], m["throat_L"]),                    # throat
        cone(w, m["throat_r"], m["bb_exit_r"], m["bb_L"]),       # backbore
    ])


# ---------------------------------------------------------------- trumpet ref
def trumpet(w):
    """Very approximate Bb trumpet (open valves), ~1.37 m incl. mouthpiece."""
    mats = [mouthpiece(w),
            cone(w, 4.6e-3, 5.85e-3, 0.24),     # leadpipe
            cyl(w, 5.85e-3, 0.62)]              # valve section / tuning slide
    # bell: Bessel horn  r(x) = B/(x0 + L - x)^eps
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    # solve x0 so r(0)=r0, r(Lb)=r1
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1)
    B = r1 * x0**eps
    n = 300
    xs = np.linspace(0, Lb, n + 1)
    for i in range(n):
        xm = 0.5 * (xs[i] + xs[i + 1])
        a = B / (x0 + Lb - xm) ** eps
        mats.append(cyl(w, a, Lb / n))
    T = chain(mats)
    ZL = z_rad(w, r1)
    return T, ZL, r1


def zin_and_uout(T, ZL):
    """input impedance and outlet-volume-velocity per unit input pressure."""
    A, Bm, Cm, D = T[0, 0], T[0, 1], T[1, 0], T[1, 1]
    Zin = (A * ZL + Bm) / (Cm * ZL + D)
    u_over_p = 1.0 / (A * ZL + Bm)
    return Zin, u_over_p


# ---------------------------------------------------------------- device
def device_parts(w, p):
    """
    p: dict of design params
      bore_d, L          main closed pipe (after mouthpiece receiver)
      bleed_d, bleed_L   inertive bleed tube at closed end
      U0                 mean flow [m3/s] for linearised jet loss at bleed exit
      ch_d, ch_L         muffler chamber
      out_d, out_L, n_out  muffler outlet holes
    returns (T_main, Z_end) where Z_end = bleed+muffler impedance at closed end,
    plus helper to get radiated U.
    """
    a = p["bore_d"] / 2
    T_main = chain([mouthpiece(w),
                    cone(w, 4.4e-3, a, 10e-3),      # receiver step / short taper
                    cyl(w, a, p["L"]),
                    cone(w, a, p.get("end_d", 2*a)/2, p.get("end_taper", 1e-3)),
                    cyl(w, p.get("end_d", 2*a)/2, p.get("end_L", 1e-4))])
    ab = p["bleed_d"] / 2
    Sb = np.pi * ab**2
    Rjet = RHO * p["U0"] / Sb**2                 # linearised exit (jet) loss
    # muffler: chamber then n_out parallel holes radiating
    ach = p["ch_d"] / 2
    ao = p["out_d"] / 2
    T_hole = cyl(w, ao, p["out_L"] + 0.6 * ao)   # incl. inner end correction
    Zh_rad = z_rad(w, ao)
    T_hole = mm(T_hole, series_R(p.get("R_out", 0.0) * p["n_out"]))  # porous/felt resistance (total)
    Zhole_in, uh = zin_and_uout(T_hole, Zh_rad)
    Zout = Zhole_in / p["n_out"]
    T_ch = cyl(w, ach, p["ch_L"])
    Zch_in, u_ch = zin_and_uout(T_ch, Zout)
    T_bleed = chain([cyl(w, ab, p["bleed_L"] + 0.6 * ab), series_R(Rjet)])
    Zb_in, u_b = zin_and_uout(T_bleed, Zch_in)
    # U radiated = U_bleed_exit * (U_holes_total / U_chamber_in)
    # u_b : U at bleed exit per p at bleed entrance
    # u_ch: U at chamber end per p at chamber entrance; p_ch_in = Zch_in*U_bexit
    # holes: U_total = n_out * uh * p_hole_in, p_hole_in = Zout * U_ch_end
    def u_rad_per_p_end():
        U_bexit = u_b                          # per unit p at closed end
        p_ch = Zch_in * U_bexit
        U_ch_end = u_ch * p_ch
        p_h = Zout * U_ch_end
        return p["n_out"] * uh * p_h
    return T_main, Zb_in, u_rad_per_p_end()


def device(w, p):
    T, Zend, urad_per_pend = device_parts(w, p)
    Zin, u_end_per_pin = zin_and_uout(T, Zend)
    p_end_per_pin = Zend * u_end_per_pin
    return Zin, urad_per_pend * p_end_per_pin


def dc_backpressure(p):
    """pressure drop across bleed at flow U0 (jet + Poiseuille), Pa"""
    ab = p["bleed_d"] / 2
    Sb = np.pi * ab**2
    jet = 0.5 * RHO * (p["U0"] / Sb) ** 2
    pois = 8 * ETA * p["bleed_L"] * p["U0"] / (np.pi * ab**4)
    return jet + pois


def spl_1m(u_over_p, w, p_mouth=2000.0):
    """free-field SPL at 1 m (monopole) for given mouthpiece pk pressure [Pa]"""
    pr = np.abs(1j * w * RHO * u_over_p * p_mouth / (4 * np.pi * 1.0))
    return 20 * np.log10(pr / np.sqrt(2) / 20e-6)


def peaks(f, Z):
    m = np.abs(Z)
    idx = np.where((m[1:-1] > m[:-2]) & (m[1:-1] > m[2:]))[0] + 1
    return f[idx], m[idx]
