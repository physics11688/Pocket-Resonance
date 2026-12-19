"""Plot / summarise sim/results/lip_sim.json -> figures/lip_regime.png + table."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, "sim/results/lip_sim.json")))
names = d.get("names", ["trumpet", "B01", "A01"])
P = 116.5 * np.arange(2, 9)
LBL = ["C4", "G4", "C5", "E5", "G5", "(B♭5)", "C6"]
col = {"trumpet": "#555", "B01": "#c0392b", "C02": "#1e8449", "A01": "#2471a3"}

fig, axs = plt.subplots(1, len(names), figsize=(5 * len(names), 5), sharey=True)
for ax, nm in zip(axs, names):
    for pm, mk in ((3000.0, "o"), (6000.0, "^")):
        r = np.array([x[:5] for x in d["regime"] if x[5] == nm and x[1] == pm])
        ok = r[:, 2] > 0
        ax.scatter(r[ok, 0], r[ok, 2], s=14, marker=mk, color=col.get(nm, "k"),
                   label=f"mouth {pm/1000:.0f} kPa")
        ax.scatter(r[~ok, 0], np.full((~ok).sum(), 160), s=10, marker="x", color="#bbb")
    for t in P:
        ax.axhline(t, color="#ddd", lw=0.8, zorder=0)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_title(nm); ax.set_xlabel("lip resonance frequency [Hz]")
    ax.set_ylim(150, 1250)
axs[0].set_ylabel("played frequency [Hz]  (x = no sustained tone)")
axs[0].legend(loc="upper left", fontsize=8)
fig.suptitle("One-mass lip model coupled to each resonator (computed, not measured)")
plt.tight_layout()
plt.savefig(os.path.join(ROOT, "figures/lip_regime.png"), dpi=110)

# table: can each partial be sustained (within 100 cents) and at what min pressure
rows = []
for nm in names:
    reg = [x for x in d["regime"] if x[5] == nm and x[2] > 0]
    thr = [x for x in d["threshold"] if x[0] == nm and x[2] == x[2]]
    line = []
    for t in P:
        hit = [x for x in reg if abs(1200 * np.log2(x[2] / t)) < 100]
        th = [x[2] for x in thr if abs(1200 * np.log2(x[3] / t)) < 100]
        cents = np.median([1200 * np.log2(x[2] / t) for x in hit]) if hit else np.nan
        line.append((len(hit), min(th) if th else np.nan, cents))
    rows.append((nm, line))
print("partial | " + " | ".join(names))
for k, t in enumerate(P):
    cells = []
    for nm, line in rows:
        n, th, c = line[k]
        cells.append("—" if n == 0 else f"{n} pts, {c:+.0f}c, thr {th/1000:.1f} kPa" if th == th else f"{n} pts, {c:+.0f}c")
    print(f"{LBL[k]:6s} {t:6.1f} | " + " | ".join(cells))
