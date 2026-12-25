"""Shared parts of the Plan T check with TrumpetForge: impedance of tv2_* designs, lips A and B, and the peak comparison
with two measured trumpets (Freour et al. 2020, digitised in TrumpetForge research/measured-ref-20261225/z_measured.json).
Lips: A = calibrated two-mode, B = z-mode ratio 1.85 (TrumpetForge default since 2026-12-22, chosen by the owner by ear).
Playing is in tf_lip_check3_fit.py. Usage (repository root): TRUMPETFORGE=<TrumpetForge>/engine/rust python3 sim/review/tf_lip_check3.py trumpet tv2_q1 c14_v2"""
import os, sys, json, types, numpy as np
import tf_lip_check2 as C
HERE = C.HERE; SIM = os.path.dirname(HERE); sys.path.insert(0, SIM); C.OUT = os.path.join(HERE, "tf_lip3")
C.LIPS = {"A": C.LIPS["two"], "B": "3.808,0.459,0.000189,1.85,0,0,2.302"}
old = C.T.z_of


def z_of(name, f):
    if not name.startswith("tv2"): return old(name, f)
    import tv2
    p = json.load(open(os.path.join(SIM, "results", name + ".json")))["tv"]
    return tv2.evaluate(types.SimpleNamespace(w=2 * np.pi * np.asarray(f, float)), p)[0]


C.T.z_of = z_of


def peaks(f, z):
    i = np.flatnonzero((z[1:-1] > z[:-2]) & (z[1:-1] > z[2:])) + 1
    out = []
    for n in range(2, 10):
        j = i[abs(1200 * np.log2(f[i] / (116.5 * n))) < 120]
        if len(j): k = j[np.argmax(z[j])]; out.append((round(float(f[k]), 1), round(float(20 * np.log10(z[k])), 1)))
        else: out.append(None)
    return out


if __name__ == "__main__":
    os.makedirs(C.OUT, exist_ok=True); f = np.arange(60., 1200., .5); out = {n: peaks(f, abs(z_of(n, f)) / C.ZC) for n in sys.argv[1:]}
    M = json.load(open(os.path.join(os.environ["TRUMPETFORGE"], "../../research/measured-ref-20261225/z_measured.json"))); fm = np.array(M["f"], float)
    for i, d in enumerate(M["db"]): out["measured_%d" % i] = peaks(fm, 10 ** (np.array(d, float) / 20))
    for n, p in out.items(): print("%-11s" % n, "dB re Zc", [q and q[1] for q in p], "c re 4th", [q and round(1200 * np.log2(q[0] / p[2][0] * 4 / k)) for k, q in zip(range(2, 10), p)])
    json.dump(out, open(os.path.join(C.OUT, "peaks.json"), "w"), indent=1)
