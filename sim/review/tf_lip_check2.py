"""Redo of tf_lip_check.py (64cab51) after two problems were found (computed only):
1. tf_lip_check.py read C-series files through opt_c07_quiet.load, which until 5b5c74d ignored
   chamber_r_mm (always 30 mm). The C09 (c08_try_a2, CH_R != 30) fit of 64cab51 was the wrong shape.
2. The fitted direct term d (Z far above the fit band) sets the lip's instantaneous load and can
   float in band-limited fits; then the lip locks to non-resonant pitches (TrumpetForge
   research/new-trumpet-20261220). Here: 30-6000 Hz plus anchor points to 24 kHz (see fit()).
Writes sim/review/tf_lip2/<name>.modes, then plays them with TrumpetForge `trumpetforge-solver modal`
(one-mode and two-mode lip) and summarises per note: median played pitch and the playing-resistance
ratio = median over shared (pressure, lip) points where both sound the note of U_trumpet/U_device.
Usage (repository root):
  OPENBLAS_NUM_THREADS=1 TRUMPETFORGE=/path/TrumpetForge/engine/rust python3 sim/review/tf_lip_check2.py
"""
import os, sys, json, subprocess, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "tf_lip2")
TF = os.environ["TRUMPETFORGE"]; sys.path.insert(0, HERE)
import tf_lip_check as T  # z_of, vf (this repository, unchanged)
E = os.path.join(TF, "target/release/trumpetforge-solver")
NAMES = ["trumpet", "c08_try_a2", "c08_try_h2", "c08_try_f"]
LIPS = {"one": "5,1.5,0.0001,1.6,0,0", "two": "3.808,0.459,0.000189,2.038,0,0,2.302"}
ZC = 1.177 * 343 / (np.pi * 8.2e-3 ** 2)
NOTES = list(116.5 * np.arange(2, 9))   # C4 G4 C5 E5 G5 Bb5 C6 (written) = partials 2-8, as slot_metric.py


def fit(name):
    """Band 30-6000 Hz (2 Hz) plus 60 log-spaced anchor points 6.5-24 kHz, so the direct term d
    (= Z of the fit far above the band, which sets the lip's instantaneous load) follows the 1D model
    instead of floating. Without anchors a 5.6 kHz trumpet fit with 0.5 % error had d = 0.12 ZC and
    locked the lip at 882 Hz over lip 250-330 Hz. Kept: lowest in-band error with 0 < d < 3 ZC."""
    fb = np.arange(30., 6000., 2.); fh = np.geomspace(6500., 24000., 60)
    f = np.r_[fb, fh]; Z = np.r_[T.z_of(name, fb), T.z_of(name, fh)]; best = None
    for n in (60, 80, 100, 120, 140):
        poles, r, d, e = T.vf(f, Z, n)
        s = 2j * np.pi * fb
        Zf = (r[None, :] / (s[:, None] - poles[None, :]) + np.conj(r)[None, :] / (s[:, None] - np.conj(poles)[None, :])).sum(1) + d
        eb = float(np.linalg.norm((Zf - Z[:len(fb)]) / np.abs(Z[:len(fb)])) / np.sqrt(len(fb)))
        if 0 < d < 3 * ZC and (best is None or eb < best[3]):
            best = (poles, r, d, eb, n)
        if best is not None and best[3] < .006:
            break
    poles, r, d, e, n = best
    lines = ["%r 0" % float(d)] + ["%r %r %r %r 0 0" % (float(a.real), float(a.imag), float(x.real), float(x.imag)) for a, x in zip(poles, r)]
    open(os.path.join(OUT, name + ".modes"), "w").write("\n".join(lines) + "\n")
    return dict(band_err=e, d_over_zc=float(d / ZC), pairs=n)


def play(name, lip):
    pre = os.path.join(OUT, "%s_%s" % (name, lip))
    subprocess.run([E, "modal", os.path.join(OUT, name + ".modes"), pre, "map", "500", "8000", "16", "100", "1000", "181", "0.4"],
                   env=dict(os.environ, TRUMPETFORGE_LIP_PROFILE=LIPS[lip]), check=True, capture_output=True)
    d = np.genfromtxt(pre + ".csv", delimiter=",", names=True, dtype=None, encoding=None); os.remove(pre + ".csv")
    ok = (d["status"] == "ok") & (d["mouthpiece_rms_pa"] > .02 * d["mouth_pa"]) & (d["clarity"] > .9)
    f = np.where(ok, d["f0_hz"], np.nan)
    c = 1200 * np.log2(f[:, None] / np.array(NOTES)[None, :])
    note = np.where(np.nanmin(np.abs(np.nan_to_num(c, nan=9e9)), 1) < 150, np.argmin(np.abs(np.nan_to_num(c, nan=9e9)), 1), -1)
    return dict(P=d["mouth_pa"], lip=d["lip_hz"], f=f, note=note, U=d["mean_flow_m3_s"])


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True); summary = {"fits": {}, "lips": {}}
    for n in NAMES:
        summary["fits"][n] = fit(n); print(n, summary["fits"][n], flush=True)
    for lip in LIPS:
        R = {n: play(n, lip) for n in NAMES}; tr = R["trumpet"]; S = {}
        for n in NAMES:
            r = R[n]; rows = []
            for k, hz in enumerate(NOTES):
                g = r["note"] == k
                med = float(np.nanmedian(1200 * np.log2(r["f"][g] / hz))) if g.any() else None
                both = g & (tr["note"] == k) & (r["P"] >= 1500) & (r["P"] <= 5000)
                ratio = float(np.median(tr["U"][both] / r["U"][both])) if both.sum() >= 3 else None
                g2 = g & (np.abs(r["P"] - 2000) < 300)
                U2 = float(np.median(r["U"][g2]) * 1e3) if g2.any() else None
                rows.append(dict(note_hz=hz, n=int(g.sum()), cents=med, resist_ratio=ratio, nshared=int(both.sum()), flow_2kPa_Ls=U2))
            S[n] = rows
        summary["lips"][lip] = S
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for lip, S in summary["lips"].items():
        print("lip", lip, "| per note C4 G4 C5 E5 G5 Bb5 C6: median cents vs note / resist ratio (trumpet U / device U, 1.5-5 kPa)")
        for n, rows in S.items():
            print("%-11s" % n, " ".join("%s/%s" % ("%+.0f" % r["cents"] if r["cents"] is not None else "-", "%.2f" % r["resist_ratio"] if r["resist_ratio"] is not None else "-") for r in rows))
