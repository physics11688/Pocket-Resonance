"""Resistance felt AT resonance (owner: 共鳴したら抵抗を感じるはず).

When the lips lock onto a resonance, the impedance peak builds a large AC
pressure in the cup that pushes back on the lips; off resonance it does not.
Here the lip tuning is swept slowly across each note (fixed mouth pressure,
DC-aware one-mass lip of review/resistance_lip_check.simulate, unchanged) and
for every lip tuning we record
  pushback = AC cup pressure rms / mouth pressure   (the felt push-back)
  flow     = mean flow through the lips
for the trumpet and the devices.  The pushback-vs-lip-tuning curve is the
"resistance profile" of each slot; compared with the trumpet's by
  peak pushback ratio, width (lip range with pushback > 50 % of its max),
  and rms dB difference of the curves.  Computed, not measured.
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/resonance_pushback.py c08_try_g4.json ...
-> results/resonance_pushback.json, figures/resonance_pushback.png"""
import os, sys, json
import numpy as np
import multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import playing_resistance as PR
RL, L = PR.RL, PR.L
RAT = np.round(np.arange(0.50, 1.051, 0.025), 3)
PMS = (2000., 4000.)
LAB = PR.LAB


def job(a):
    n, i, r, pm = a
    res = RL.simulate(n, 116.5 * i * r, pm, True)
    if res is None:
        return n, i, r, pm, None
    p, u, mx = res
    f0, rms, _ = L.analyse(p, pm)
    if f0 <= 0 or rms < 20 or mx > RL.QMAX:
        return n, i, r, pm, dict(push=0.0, q=float(u[-int(.15 * L.FS):].mean()), f0=0.0)
    nt = int(round(max(1, int(.15 * f0)) * L.FS / f0))
    return n, i, r, pm, dict(push=float(rms / pm), q=float(u[-nt:].mean()), f0=float(f0))


if __name__ == "__main__":
    names = PR.prepare(sys.argv[1:])
    jobs = [(n, i, r, pm) for n in names for i in range(2, 9) for r in RAT for pm in PMS]
    with mp.get_context("fork").Pool(4) as pool:
        R = pool.map(job, jobs, chunksize=4)
    d = {(n, i, r, pm): v for n, i, r, pm, v in R}
    def on_note(v, i):        # sounding the intended partial (+-100 c)
        return v and v["f0"] > 0 and abs(1200 * np.log2(v["f0"] / (116.5 * i))) < 100
    out = {}
    for pm in PMS:
        print(f"--- {pm/1000:.0f} kPa: per note  peak-pushback ratio / slot width ratio / curve rms diff dB  (re trumpet)")
        for n in names[1:]:
            row = []
            for i in range(2, 9):
                ct = np.array([d[("trumpet", i, r, pm)]["push"] if on_note(d[("trumpet", i, r, pm)], i) else 0 for r in RAT])
                cd = np.array([d[(n, i, r, pm)]["push"] if on_note(d[(n, i, r, pm)], i) else 0 for r in RAT])
                if ct.max() == 0 or cd.max() == 0:
                    row.append(None); continue
                wt = (ct > .5 * ct.max()).sum(); wd = (cd > .5 * cd.max()).sum()
                both = (ct > 0) & (cd > 0)
                diff = float(np.sqrt(np.mean((20 * np.log10(cd[both] / ct[both])) ** 2))) if both.any() else None
                row.append(dict(peak=float(cd.max() / ct.max()), width=float(wd / wt), rms_dB=diff,
                                curve_t=ct.tolist(), curve_d=cd.tolist()))
            out[f"{n}@{pm:.0f}"] = row
            print(f"{n:12s} " + " ".join(f"{l}:" + ("  ---        " if x is None else f"{x['peak']:.2f}/{x['width']:.2f}/{x['rms_dB'] if x['rms_dB'] is not None else float('nan'):.1f}") for l, x in zip(LAB, row)))
    json.dump(dict(status="computed: DC-aware one-mass lip sweep", ratios=RAT.tolist(), results=out),
              open(os.path.join(HERE, "results/resonance_pushback.json"), "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 7, figsize=(17, 5.2), sharey="row")
    cols = {"trumpet": "k"}; pal = ["#d98c2b", "#5b8fd6", "#2f9e5b", "#b44bb4"]
    for j, pm in enumerate(PMS):
        for i in range(2, 9):
            a = ax[j, i - 2]
            for k, n in enumerate(names):
                c = [d[(n, i, r, pm)]["push"] if on_note(d[(n, i, r, pm)], i) else np.nan for r in RAT]
                a.plot(RAT, c, color=cols.get(n, pal[(k - 1) % 4]), lw=2 if n == "trumpet" else 1.2, label=n.replace("c08_try_", ""))
            a.set_title(f"{LAB[i-2]}  {pm/1000:.0f} kPa", fontsize=9); a.grid(alpha=.3)
            if j == 1: a.set_xlabel("lip tuning / note")
        ax[j, 0].set_ylabel("push-back (AC cup p / mouth p)")
    ax[0, 0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(HERE, "..", "figures", "resonance_pushback.png"), dpi=100)
