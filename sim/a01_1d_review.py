"""
Independent 1D (transfer-matrix, visco-thermal losses) model of prototype A01
(parallel three-cavity resonator), built from prototypes/A01/model.scad.
Written by Claude as a cross-check of the 3D finite-volume eigenmode result.

Assumptions (same conventions as sim/acoustics.py):
 - mouthpiece: generic 7C-like (acoustics1d.mouthpiece), shank tip -> 2 mm cone
   to 8 mm -> 8 mm hole (4 mm) -> plenum (r 25.5 mm, 12 cm3) incl. 0.4 mm gasket
 - each branch: inlet tube -> cylindrical cavity (H 55 mm + gaskets) -> outlet
   tube -> radiation to free air; internal end corrections 0.6 a at both tube ends
 - mean flow U0 split equally over the 3 branches; quasi-steady jet loss
   rho*U/S^2 (linearised) at the inlet-tube exit and at the outlet exit
 - tubes protruding into the cavity are not subtracted from cavity volume
"""
import numpy as np
import acoustics as A

RHO = A.RHO
GEOM = dict(H=55.0, Ri=[10.9, 13.5, 11.6], di=[7.0, 4.5, 4.8], Li=[3.0, 34.0, 29.3],
            do=[4.5, 4.5, 4.5], Lo=[36.9, 28.0, 13.6], plenum_r=25.5,
            plenum_v=12000.0, gasket=0.4)


def _branch(w, i, g, U0):
    mm = 1e-3
    ai, ao = g["di"][i] / 2 * mm, g["do"][i] / 2 * mm
    Si, So = np.pi * ai**2, np.pi * ao**2
    Ub = U0 / 3
    T = A.chain([
        A.cyl(w, ai, g["Li"][i] * mm + 1.2 * ai),
        A.series_R(RHO * Ub / Si**2),
        A.cyl(w, g["Ri"][i] * mm, (g["H"] + 2 * g["gasket"]) * mm),
        A.cyl(w, ao, g["Lo"][i] * mm + 0.6 * ao),
        A.series_R(RHO * Ub / So**2),
    ])
    ZL = A.z_rad(w, ao)
    Zin, u = A.zin_and_uout(T, ZL)
    return Zin, u          # u: outlet volume velocity per unit branch-input pressure


def a01(w, g=GEOM, U0=2e-4):
    """returns (Z_in at lips, radiated U per unit lip-side pressure)"""
    mm = 1e-3
    pr = g["plenum_r"] * mm
    ph = g["plenum_v"] / (np.pi * g["plenum_r"]**2) * mm + g["gasket"] * mm
    Zs, us = zip(*[_branch(w, i, g, U0) for i in range(3)])
    Ypar = sum(1 / z for z in Zs)
    Zpl = 1 / Ypar
    T_front = A.chain([A.mouthpiece(w),
                       A.cone(w, 4.4e-3, 4.0e-3, 2e-3),
                       A.cyl(w, 4.0e-3, 4e-3),
                       A.cyl(w, pr, ph)])
    Zin, u_end = A.zin_and_uout(T_front, Zpl)
    p_end = Zpl * u_end                          # plenum pressure per input p
    urad = p_end * sum(us)                       # coherent sum of 3 outlets
    return Zin, urad


def dc_pressure_drop(g=GEOM, U0=2e-4):
    """jet + Poiseuille loss of one branch with U0/3 (branches in parallel)."""
    mm = 1e-3
    tot = 0
    for d, L in ((g["di"][1], g["Li"][1]), (g["do"][1], g["Lo"][1])):
        a = d / 2 * mm; S = np.pi * a**2; U = U0 / 3
        tot += 0.5 * RHO * (U / S)**2 + 8 * A.ETA * L * mm * U / (np.pi * a**4)
    return tot
