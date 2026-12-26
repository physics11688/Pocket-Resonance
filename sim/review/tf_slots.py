"""How firmly TrumpetForge's lips lock to each note ("atari", computed).  For every mouth pressure, over the lip-frequency steps:
width = range of lip tuning (cents) that plays the note; pull = pitch change per lip change inside the slot (small = firm);
settings and cents re the trumpet.  Median over fm = 3600/4400/5200 Hz of tf_lip_check3_fit.py play.
Usage: python3 sim/review/tf_slots.py trumpet tv2_s1 tv2_u2 -> tf_lip3/slots_<last>.json"""
import os, sys, json, numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tf_lip3"); names = sys.argv[1:]; NOTE = ["C4", "G4", "C5", "E5", "G5", "Bb5", "C6"]; out = {}


def slots(r):
    P, l, f, n = (np.asarray(r[k], float) for k in ("P", "lip", "f", "note")); L = np.unique(l); st = np.median(np.diff(1200 * np.log2(L))) if len(L) > 1 else 0; rows = []
    for k in range(7):
        w, s = [], []
        for p in np.unique(P):
            g = (P == p) & (n == k)
            if not g.any(): continue
            x, y = 1200 * np.log2(l[g]), 1200 * np.log2(f[g]); o = np.argsort(x); x, y = x[o], y[o]; w.append(len(x) * st)
            if len(x) >= 5: s.append(np.polyfit(x, y, 1)[0])
        g = n == k; rows.append([float(g.sum()), float(np.median(w)) if w else 0., float(np.median(s)) if s else np.nan, float(np.median(f[g])) if g.any() else np.nan, float(P[g].min()) if g.any() else np.nan])
    return np.array(rows)


for lip in "AB":
    R = {n: np.array([slots(np.load(os.path.join(D, f"{n}_fm{m}_{lip}.npz"))) for m in (3600, 4400, 5200)]) for n in names}; T = R["trumpet"]
    print("lip", lip, NOTE)
    for n in names:
        m = np.nanmedian(R[n], 0); c = np.nanmedian(1200 * np.log2(R[n][:, :, 3] / T[:, :, 3]), 0); out[f"{lip}|{n}"] = dict(settings=m[:, 0].tolist(), width_cents=m[:, 1].round(0).tolist(), pull=m[:, 2].round(3).tolist(), cents_re_trumpet=c.round(1).tolist(), pmin=m[:, 4].tolist())
        print(f"{n:9s} settings {m[:,0].astype(int).tolist()} width {m[:,1].round(0).astype(int).tolist()} pull {m[:,2].round(3).tolist()} cents {c.round(0).tolist()} pmin {m[:,4].tolist()}")
json.dump(out, open(os.path.join(D, f"slots_{names[-1]}.json"), "w"), indent=1)
