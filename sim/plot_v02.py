"""Figure: v0.2 bore profile and input impedance vs trumpet and v0.1 (computed)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import acoustics as A, opt_v02_bore as O

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
x = json.load(open(os.path.join(ROOT, "sim/results/v02_bore.json")))["x"]
f = np.linspace(100, 1300, 2400); w = 2 * np.pi * f
T, ZL, _ = A.trumpet(w); Zt = A.zin_and_uout(T, ZL)[0]
B = dict(bore_d=9.5e-3, L=1.255, bleed_d=3e-3, bleed_L=0.10, U0=2e-4, ch_d=42e-3, ch_L=0.072,
         out_d=2.5e-3, out_L=2.5e-3, n_out=7, R_out=2e6, end_d=15.8e-3, end_L=0.059, end_taper=0.02)
Zb = A.device(w, B)[0]
Zc = O.zin(x, w, A.mouthpiece(w))
fig, ax = plt.subplots(2, 1, figsize=(10, 8))
rs, dl = O.profile(x)
s = (np.arange(len(rs)) + 0.5) * dl
ax[0].plot(s * 1e3, 2e3 * rs, color="#1e8449", label="v0.2 (C02) bore diameter")
ax[0].axhline(9.5, color="#c0392b", ls="--", label="v0.1 bore 9.5 mm")
ax[0].set_xlabel("distance from mouthpiece shank tip [mm]"); ax[0].set_ylabel("diameter [mm]")
ax[0].legend(); ax[0].set_title("Closed-pipe v0.2: optimised bore (closed end + bleed + muffler at right)")
for Z, lab, c in ((Zt, "trumpet (model)", "#888"), (Zb, "v0.1", "#c0392b"), (Zc, "v0.2 (C02)", "#1e8449")):
    ax[1].plot(f, np.abs(Z) / 1e6, label=lab, color=c)
for n in range(2, 11):
    ax[1].axvline(116.5 * n, color="#ddd", lw=0.8, zorder=0)
ax[1].set_xlabel("Hz"); ax[1].set_ylabel("|Z_in| at lips [MPa·s/m³]"); ax[1].legend()
ax[1].set_title("Input impedance (computed, 1D lossy model)")
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures/v02_bore_impedance.png"), dpi=110)
