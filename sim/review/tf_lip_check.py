"""Cross-check of the C-series lip results with a second lip model (TrumpetForge modal player).

Computed only. Z(f) of the 1D trumpet reference and of a C-series result file is taken from this
repository's own code (acoustics.trumpet, eval_c06.z_of), vector-fitted to pole/residue pairs and
written as .modes files for `trumpetforge-solver modal` (TrumpetForge engine/rust, private repo).
The modal player is linear acoustics (no static/mean-flow loss) with the same lip-flow coupling
as the TrumpetForge 3D solver; validated there against 3D lip runs (f0 within 0.5 Hz).

Usage (from the repository root):
  OPENBLAS_NUM_THREADS=1 TRUMPETFORGE=/path/to/TrumpetForge/engine/rust \
    python3 sim/review/tf_lip_check.py trumpet c08_try_a2 c04_feel
Then, per model and lip (one-mode: 5,1.5,0.0001,1.6,0,0; two-mode: 3.808,0.459,0.000189,2.038,0,0,2.302):
  TRUMPETFORGE_LIP_PROFILE=<lip> trumpetforge-solver modal sim/review/tf_lip/<model>.modes OUT map 500 8000 16 100 1000 181 0.4
"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); SIM = os.path.dirname(HERE)
OUT = os.path.join(HERE, "tf_lip")
sys.path.insert(0, SIM); sys.path.insert(0, os.environ["TRUMPETFORGE"])
import modal_fit as MF  # TrumpetForge engine/rust/modal_fit.py


def z_of(name, f):
    cwd = os.getcwd(); os.chdir(SIM)
    try:
        if name == "trumpet":
            import acoustics as A
            T, ZL, _ = A.trumpet(2 * np.pi * f)
            return A.zin_and_uout(T, ZL)[0]
        import eval_c06 as EC
        return EC.z_of(name + ".json", f)
    finally:
        os.chdir(cwd)


def vf(f, Z, pairs, iters=15):
    s = 2j * np.pi * f; w = 1 / np.abs(Z)
    w0 = 2 * np.pi * np.linspace(f[0], f[-1], pairs); poles = -w0 / 100 + 1j * w0
    for _ in range(iters):
        poles = MF.relocate(s, [Z], [w], poles)
    r, d = MF.residues(s, Z, w, poles)
    return poles, r, d, float(np.linalg.norm((MF.evaluate(s, poles, r, d) - Z) * w) / np.sqrt(len(s)))


if __name__ == "__main__":
    f = np.arange(30., 4000., 2.)
    for name in sys.argv[1:]:
        # The trumpet fit with 40 pairs to 4 kHz has a negative instantaneous impedance at the
        # player's time step; 24 pairs to 3 kHz is used for it (weighted rms error 0.7 %).
        fmax, pairs = (3000., 24) if name == "trumpet" else (4000., 40)
        m = f <= fmax; Z = z_of(name, f)
        poles, r, d, e = vf(f[m], Z[m], pairs)
        lines = ["%r 0" % float(d)] + ["%r %r %r %r 0 0" % (float(a.real), float(a.imag), float(x.real), float(x.imag)) for a, x in zip(poles, r)]
        open(os.path.join(OUT, name + ".modes"), "w").write("\n".join(lines) + "\n")
        print(name, "weighted rms fit error %.2e" % e)
