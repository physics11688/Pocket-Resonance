"""Which micro-perforated shunt (opt_c08_lowres.mpp_shunt) gives trumpet-like
peak Q (5th..9th) AND a smooth 1.1-3 kHz |Z| (no reflection comb)?  Impedance
only (fast), on a given design.  Computed, 1D, hypothesis test.
Run: cd sim && python3 mpp_target.py c22.json -> results/mpp_target_<design>.json"""
import os, sys, json, copy, itertools
import numpy as np
from scipy.ndimage import gaussian_filter1d
import feel_robust as FR, root_cause_q as RQ, opt_c07_quiet as Q7
fh = np.arange(1100, 3000, 1.0)


def comb(z):
    l = 20 * np.log10(np.abs(z)); return float(np.std(l - gaussian_filter1d(l, 60)))


def measure(d, tag, zt_q=None):
    fn = FR._file(d, tag); s = 2 ** (2.5 / 1200)
    q = RQ.qs(FR.EV.z_of(fn, RQ.f / s)); c = comb(FR.EV.z_of(fn, fh / s))
    return [x["Q"] for x in q], c


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "c22.json"; base = FR.load(name)
    base["termination"] = {k: v for k, v in base["termination"].items() if not k.startswith(("mpp_", "mesh_"))}
    QT = [x["Q"] for x in RQ.qs(Q7.E.Model(RQ.f, n=140).zt)]; CT = comb(Q7.E.Model(fh, n=140).zt)
    q0, c0 = measure(base, "mt0"); print("trumpet Q", np.round(QT, 1), "comb", round(CT, 2)); print("device  Q", np.round(q0, 1), "comb", round(c0, 2))
    rows = []
    MESH = os.environ.get("MESH", "0") == "1"
    grid = (itertools.product([float(x) for x in os.environ.get("XS", "1").split(",")], (0.5, 1, 2, 4, 8), (5, 10, 20, 40)) if MESH else
            itertools.product((0.5, 0.7, 1.0), (10, 20, 40, 80, 160, 300), (1, 2, 4, 8, 15)))
    if os.environ.get("RS"):
        RS = [float(x) for x in os.environ["RS"].split(",")]; VS = [float(x) for x in os.environ.get("VS", "5,10,20").split(",")]
        grid = itertools.product([float(x) for x in os.environ.get("XS", "1").split(",")], RS, VS)
    for hd, n, v in grid:
        d = copy.deepcopy(base)
        if MESH:   # hd unused; n = R [MPa s/m3]; v = cavity cc
            d["termination"].update(mpp_hole_d_mm=1.0, mpp_N_n=0, mpp_cav_cc=1.0, mesh_R=n, mesh_cav_cc=v, mesh_pos_x=hd)
        else:
            d["termination"].update(mpp_hole_d_mm=hd, mpp_N_n=n, mpp_cav_cc=v)
        q, c = measure(d, "mt1"); r = np.log(np.array(q) / QT)
        rows.append(dict(x=hd, n=n, v=v, Q=np.round(q, 1).tolist(), comb=round(c, 3),
                         qerr57=float(np.sqrt(np.mean(r[3:6] ** 2))),
                         qlow=float(sum(max(0, -x - 0.03) for j, x in enumerate(r) if j in (0, 1, 2, 3, 4, 6))), q8=float(q[6] / QT[6]), q9=float(q[7] / QT[7])))
    if os.environ.get("RS"):   # primary notes (2-6, 8) must keep >= ~97 % of the trumpet's Q
        rows.sort(key=lambda r: 5 * r["qlow"] + r["qerr57"] + 0.3 * max(0, r["comb"] - CT))
    else:
        rows.sort(key=lambda r: r["qerr57"] + max(0, 0.9 - r["q8"]) * 3 + 0.3 * max(0, r["comb"] - CT))
    for r in rows[:12]: print(r)
    json.dump(dict(design=name, trumpet_Q=QT, trumpet_comb=CT, device_Q=q0, device_comb=c0, rows=rows),
              open(os.path.join(FR.HERE, "results", ("mesh_target2_" if os.environ.get("RS") else "mesh_target_" if MESH else "mpp_target_") + name.replace(".json", "") + ".json"), "w"), indent=1)
