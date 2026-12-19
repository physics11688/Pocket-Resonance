"""C02 muffler WITHOUT foam (owner instruction 2026-12-20: スポンジいらない).

Without the foam, chamber (100 cc) + 7 short holes form a Helmholtz resonator
near 500 Hz, so C5 leaks ~+36 dB (sim/foam_sensitivity.py).  Here the outlet
is a single long, wider tube (reactive low-pass: bleed mass - chamber
compliance - outlet mass), so the chamber resonance sits far below the lowest
playing partial (233 Hz) and nothing relies on a dissipative plug.

Evaluated for the C02 bore (results/v02_bore.json) in the 1D model:
  peak shift / height vs C02-with-foam, spurious peaks 60-1100 Hz,
  radiated volume velocity vs the reference trumpet at equal mouthpiece
  pressure (computed level difference, NOT a measured SPL),
  mean-flow loss at 0.2 L/s (Churchill friction + K: jet 1.0 into chamber,
  outlet entrance 0.5 + exit 1.0).
Usage: python3 sim/muffler_nofoam.py -> sim/results/muffler_nofoam.json
"""
import os, json, itertools
import numpy as np
import acoustics as A
import opt_v02_bore as O

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
X = json.load(open(os.path.join(ROOT, "sim/results/v02_bore.json")))["x"]
F = np.linspace(60, 1100, 2081); W = 2 * np.pi * F
TGT = 116.5 * np.arange(2, 9)
U0 = 2e-4


def chain_bore(w):
    rs, dl = O.profile(X)
    return A.chain([A.mouthpiece(w), A.cone(w, 4.4e-3, rs[0], 10e-3, n=5)] + [A.cyl(w, a, dl) for a in rs])


def end_chain(w, m):
    """bleed -> chamber -> [tube -> chamber2] -> outlet tube(s); returns T, outlet radius, n."""
    ab = m["bleed_d"] / 2; Sb = np.pi * ab**2
    T = [A.cyl(w, ab, m["bleed_L"] + 0.6 * ab), A.series_R(A.RHO * U0 / Sb**2),
         A.cyl(w, m["ch_d"] / 2, m["ch_L"])]
    if m.get("ch2_L", 0) > 0:
        a2 = m["mid_d"] / 2; S2 = np.pi * a2**2
        T += [A.cyl(w, a2, m["mid_L"] + 1.2 * a2), A.series_R(0.5 * A.RHO * U0 / S2**2),
              A.cyl(w, m["ch_d"] / 2, m["ch2_L"])]
    ao = m["out_d"] / 2; So = np.pi * ao**2; n = m.get("n_out", 1)
    # n identical outlet tubes in parallel == one tube with n x area, same length
    aeq = ao * np.sqrt(n)
    T += [A.cyl(w, aeq, m["out_L"] + 0.6 * ao), A.series_R(0.5 * A.RHO * U0 / (n * So)**2)]
    return A.chain(T), aeq


def evaluate(m, Tb=None, w=W):
    Tb = chain_bore(w) if Tb is None else Tb
    Te, aeq = end_chain(w, m)
    Zin, uo = A.zin_and_uout(A.mm(Tb, Te), A.z_rad(w, aeq))
    return Zin, uo


def peaks(Z):
    mg = abs(Z); i = np.where((mg[1:-1] > mg[:-2]) & (mg[1:-1] > mg[2:]))[0] + 1
    return F[i], mg[i]


def dc(m, q=U0):
    rs, dl = O.profile(X)
    d = sum(O.pipe_drop(q, 2 * a, dl) for a in rs)
    d += O.pipe_drop(q, m["bleed_d"], m["bleed_L"], k=1.0)
    if m.get("ch2_L", 0) > 0:
        d += O.pipe_drop(q, m["mid_d"], m["mid_L"], k=1.5)
    n = m.get("n_out", 1)
    d += O.pipe_drop(q / n, m["out_d"], m["out_L"], k=1.5)
    return d


def helmholtz(m):
    V = np.pi * (m["ch_d"] / 2)**2 * m["ch_L"]
    n = m.get("n_out", 1); ao = m["out_d"] / 2
    S = n * np.pi * ao**2; Le = m["out_L"] + 1.4 * ao
    return A.C / (2 * np.pi) * np.sqrt(S / (V * Le))


BASE = dict(bleed_d=X[-2] * 1e-3, bleed_L=X[-1] * 1e-3, ch_d=42e-3, ch_L=0.072)

if __name__ == "__main__":
    Tb = chain_bore(W)
    T, ZL, _ = A.trumpet(W); Zt, ut = A.zin_and_uout(T, ZL)
    tf, tm = peaks(Zt)
    TP = np.array([tf[np.argmin(abs(tf - t))] for t in TGT])
    ut_at = np.array([abs(ut[np.argmin(abs(F - f))]) for f in TP])
    # reference: C02 with foam (as designed)
    Zf, uf = O.zin(X, W, A.mouthpiece(W)), O.radiated(X, W)[1]
    ff, fm = peaks(Zf)
    ref_pk = [(ff[np.argmin(abs(ff - t))], fm[np.argmin(abs(ff - t))]) for t in TP]

    def report(m):
        Z, uo = evaluate(m, Tb)
        pf, pm = peaks(Z)
        cents, rel, rad = [], [], []
        for (f0, m0), t in zip(ref_pk, TP):
            j = np.argmin(abs(pf - t)); cents.append(1200 * np.log2(pf[j] / f0)); rel.append(pm[j] / m0)
            k = np.argmin(abs(F - pf[j])); rad.append(20 * np.log10(abs(uo[k]) / ut_at[list(TP).index(t)]))
        spur = [(round(f, 1), round(v / 1e6, 1)) for f, v in zip(pf, pm)
                if np.min(abs(1200 * np.log2(f / TGT))) > 120 and v > 10e6]
        return dict(m=m, f_helmholtz=helmholtz(m), cents_vs_foamC02=cents, height_vs_foamC02=rel,
                    rad_db_vs_trumpet=rad, spurious=spur, dc_Pa=dc(m))

    out = {}
    # C02 with foam / without foam (7 holes) for reference
    rad_f = [20 * np.log10(abs(uf[np.argmin(abs(F - f))]) / u) for (f, _), u in zip(ref_pk, ut_at)]
    out["C02_foam"] = dict(rad_db_vs_trumpet=rad_f, dc_Pa=O.dc_drop(X))
    O.R_FOAM = 0.0
    Z0, u0 = O.radiated(X, W)
    out["C02_nofoam_holes"] = dict(rad_db_vs_trumpet=[20 * np.log10(abs(u0[np.argmin(abs(F - f))]) / u)
                                                      for (f, _), u in zip(ref_pk, ut_at)], dc_Pa=O.dc_drop(X))
    O.R_FOAM = 2e6
    for k in ("C02_foam", "C02_nofoam_holes"):
        print(f"{k:18s} rad dB {np.round(out[k]['rad_db_vs_trumpet']).astype(int)} dc {out[k]['dc_Pa']:.0f} Pa")

    rows = []
    for od, oL, chL in itertools.product([4e-3, 5e-3, 6e-3, 7e-3, 8e-3], [0.04, 0.07, 0.1, 0.13, 0.16], [0.072]):
        m = dict(BASE, out_d=od, out_L=oL, ch_L=chL)
        r = report(m); rows.append(r)
    for r in sorted(rows, key=lambda r: max(r["rad_db_vs_trumpet"])):
        mm_ = r["m"]
        print(f"out {mm_['out_d']*1e3:.0f}x{mm_['out_L']*1e3:3.0f} mm fH {r['f_helmholtz']:5.1f} Hz  rad {np.round(r['rad_db_vs_trumpet']).astype(int)}"
              f"  dcent {np.round(r['cents_vs_foamC02']).astype(int)} h {np.round(r['height_vs_foamC02'],2)} dc {r['dc_Pa']:.0f} spur {r['spurious']}")
    out["sweep"] = rows
    json.dump(out, open(os.path.join(ROOT, "sim/results/muffler_nofoam.json"), "w"), indent=1, default=float)
