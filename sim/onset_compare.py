"""Run ChatGPT's linear self-oscillation screening (sim/review/slotting_onset.py,
imported unchanged) on additional Claude candidates, e.g. C05.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/onset_compare.py c05_bell.json [...]
-> sim/results/onset_compare.json (summary per model and partial). 1D, computed."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "review"))
cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import slotting_onset as S
import opt_c04_feel as C
os.chdir(cwd)
extra = sys.argv[1:]
_orig = S.curves


def curves(f):
    z, dc = _orig(f)
    m = S.B.E.Model(f, n=140)
    for fn in extra:
        c = json.load(open(os.path.join(HERE, "results", fn)))
        p = np.array(c["main"]); t = np.array([c["termination"][k] for k in
                                               ("bleed_d_mm", "bleed_L_mm", "chamber_cc", "outlet_d_mm", "outlet_L_mm")])
        name = fn.split("_")[0].upper()
        z[name], _ = C.evaluate(m, p, t, n=160)
        dc[name] = np.array([S.R.mp(q) for q in S.Q_GRID]) + np.array([C.dc(p, t, q) if q else 0. for q in S.Q_GRID])
    for k in ("mouthpiece", "resistive"):
        z.pop(k, None); dc.pop(k, None)
    return z, dc


S.curves = curves
out = S.run(step=.5)
summ = out["summary"]
c4 = {}
for r in out["rows"]:
    if r["partial"] == 2 and r["lip_Q"] == 5.0 and r["gap_mm"] == 0.1 and r["first"]:
        c4.setdefault(r["name"], []).append((round(r["lip_ratio"], 3), r["class"], round(1200 * np.log2(r["first"]["f_Hz"] / r["reference_Hz"])),
                                            round(r["first"].get("mouth_Pa", np.nan)) if r["first"].get("mouth_Pa") else None))
json.dump(dict(status=out["status"], summary=summ, c4_first_crossings=c4), open(os.path.join(HERE, "results/onset_compare.json"), "w"), indent=1)
keys = ("target_count", "same_mode_count", "within_100_cent_count")
print("model     partial: target(+-50c) / same-mode / within100  (nominal Q5, gap 0.1 mm, 21 lip tunings)")
for n, s in summ.items():
    print(f"{n:14s}", "  ".join(f"{r['partial']}:{r['target_count']}/{r['same_mode_count']}/{r['within_100_cent_count']}" for r in s["nominal"]))
