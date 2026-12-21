"""What does the bell do?  Thought experiment (computed, 1D): cut the trumpet's
Bessel bell at radius r_cut and terminate it with a perfectly absorbing
(anechoic, Z = rho c / S) load instead of radiating.  If the input impedance
stays trumpet-like, the bell's job is the FLARE (frequency-dependent reflection)
and whatever lies beyond the cut only has to absorb, not radiate.
Run: cd sim && python3 bell_think.py -> results/bell_think.json"""
import os, json
import numpy as np
import acoustics as A
import root_cause_q as RQ
HERE = os.path.dirname(os.path.abspath(__file__))
f = RQ.f; w = 2 * np.pi * f; fh = np.arange(1000, 3000, 1.0); wh = 2 * np.pi * fh


def trumpet_cut(w, r_cut, load="anechoic"):
    mats = [A.mouthpiece(w), A.cone(w, 4.6e-3, 5.85e-3, 0.24), A.cyl(w, 5.85e-3, 0.62)]
    Lb, r0, r1, eps = 0.47, 5.85e-3, 61e-3, 0.75
    x0 = Lb / ((r1 / r0) ** (1 / eps) - 1); B = r1 * x0 ** eps
    xs = np.linspace(0, Lb, 301); a = None; xcut = Lb
    for i in range(300):
        xm = .5 * (xs[i] + xs[i + 1]); a = B / (x0 + Lb - xm) ** eps
        if a > r_cut: xcut = xm; break
        mats.append(A.cyl(w, a, Lb / 300))
    a_end = min(a, r_cut)
    ZL = A.RHO * A.C / (np.pi * a_end ** 2) * np.ones_like(w) if load == "anechoic" else A.z_rad(w, a_end)
    return A.chain(mats), ZL, a_end, xcut


def summary(T, ZL):
    z, u = A.zin_and_uout(T, ZL); q = RQ.qs(z)
    return z, [x["f"] for x in q], [x["Q"] for x in q]


if __name__ == "__main__":
    T, ZL, _ = A.trumpet(w); zt, ft, Qt = summary(T, ZL)
    Th, ZLh, _ = A.trumpet(wh); zth = A.zin_and_uout(Th, ZLh)[0]
    out = dict(trumpet=dict(f=ft, Q=Qt)); print("trumpet       Q", np.round(Qt, 1))
    for rc in (61e-3, 40e-3, 30e-3, 20e-3, 12e-3):
        for load in ("anechoic", "radiate"):
            T, ZL, a, xc = trumpet_cut(w, rc, load); z, fc, Qc = summary(T, ZL)
            Th, ZLh, _, _ = trumpet_cut(wh, rc, load); zh = A.zin_and_uout(Th, ZLh)[0]
            cents = 1200 * np.log2(np.array(fc) / ft)
            hi = float(np.sqrt(np.mean((20 * np.log10(abs(zh) / abs(zth))) ** 2)))
            k = f"cut{rc*2e3:.0f}mm_{load}"
            out[k] = dict(cut_at_mm_from_bell_start=round(xc * 1e3), cents=cents.tolist(), Q=Qc, hiband_rms_dB=hi)
            print(f"{k:22s} bell kept {xc*1e3:4.0f} mm  cents {np.round(cents,0)}  Q {np.round(Qc,1)}  1-3kHz diff {hi:.1f} dB")
    json.dump(out, open(os.path.join(HERE, "results", "bell_think.json"), "w"), indent=1)


def duct_case(rc, m):
    """bell cut at radius rc opening into a WIDE anechoic duct (diameter m x mouth):
    Z_L = rho c / S_duct + mouth end-correction mass (0.6 a)."""
    T, _, a, xc = trumpet_cut(w, rc, "anechoic"); D = a * m
    ZL = A.RHO * A.C / (np.pi * D ** 2) + 1j * w * A.RHO * 0.6 * a / (np.pi * a ** 2)
    return summary(T, ZL)


if __name__ == "__main__":
    for rc in (61e-3, 40e-3, 30e-3):
        for m in (2, 3, 4, 6):
            z, fc, Qc = duct_case(rc, m); cents = 1200 * np.log2(np.array(fc) / ft)
            out[f"cut{rc*2e3:.0f}mm_duct{m}x"] = dict(cents=cents.tolist(), Q=Qc)
            print(f"cut{rc*2e3:.0f}mm into {m}x anechoic duct  cents {np.round(cents,0)}  Q {np.round(Qc,1)}")
    json.dump(out, open(os.path.join(HERE, "results", "bell_think.json"), "w"), indent=1)
