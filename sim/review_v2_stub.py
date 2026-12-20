"""Claude's held-out v2 check (review_v2.py conditions) for ChatGPT's R9, whose
closed stub sits part-way along the main bore ('stub_section'), which
eval_c06.z_of cannot represent.  The input impedance, the static resistance
and the leak-transfer for loudness are taken from ChatGPT's own code
(review/r8_branch.response, transfer_fit.C.dc, as in review/r8_branch_test.py;
imported, not changed); the lip metrics are feel_robust's v2 functions.
Run: cd sim && python3 review_v2_stub.py -> results/review_v2_stub_R9.json"""
import os, sys, json, copy
import numpy as np
from multiprocessing import Pool
import feel_robust as FR
HERE = FR.HERE; sys.path.insert(0, os.path.join(HERE, "review"))
cwd = os.getcwd(); os.chdir(os.path.join(HERE, "review"))
import r8_branch as RB
os.chdir(cwd)
L = FR.L


def setup(tag, d, warp):
    RB.models[tag] = d
    key = (tag, d.get("stub_section", 160), d["termination"]["absorber_d_mm"])
    sc = 2 ** (warp / 1200)
    L._Z[tag] = np.fft.irfft(RB.response(key, FR._F / sc)[0], L.NFFT)[: L.NFFT // 2]
    t = np.array(list(d["termination"].values()))
    qs = np.arange(1, 6) * 1e-4
    dc = max((RB.C.R.mp(q) + RB.C.dc(np.array(d["main"]), t, q)) / (RB.C.R.mp(q) + RB.C.R.trumpet(q)) for q in qs)
    fl = FR.LP.freqs(); g = RB.response(key, fl)[1]; gt = RB.C.E.Model(fl).gt
    loud = max(max(FR.LP.rel_dBA(fl, g, gt, pm=p)) for p in (3000., 5000.))
    return dict(dc_max=float(dc), loud_max=float(loud), sound100=[0] * 7, cents=[None] * 7, capN2=0.0, capN4=0.0)


if __name__ == "__main__":
    FR._pg()
    g = json.load(open(os.path.join(HERE, "review", "r8_branch_test.json")))["geometry"]
    out = {}
    for w in (-2.0, 0.0, 1.0, 4.0, 7.0):
        out[f"R9|w{w:+.0f}"] = setup(f"R9w{w:+.0f}", copy.deepcopy(g), w)
    rng = np.random.default_rng(7)
    for i in range(6):
        d = FR.perturb(g, rng); d["stub_section"] = g["stub_section"]
        out[f"R9|mc{i}"] = setup(f"R9mc{i}", d, 2.5)
    tags = {k: ("R9" + k.split("|")[1]) for k in out}
    with Pool(os.cpu_count()) as p:
        R1 = p.map(FR._onset2, [(t, n) for t in tags.values() for n in range(7)], chunksize=1)
        R2 = p.map(FR._glide2, [(t, pm, up) for t in tags.values() for pm in (2000., 4000.) for up in (True, False)], chunksize=1)
    inv = {v: k for k, v in tags.items()}
    for t, n, cs in R1:
        out[inv[t]]["sound100"][n] = len(cs)
        out[inv[t]]["cents"][n] = float(np.median(cs) - FR.TRUMPET2["med"][n]) if cs else None
    for t, pm, v in R2:
        out[inv[t]][f"capN{int(pm / 1000)}"] += float(v)
    vs = list(out.values()); T2 = FR.TRUMPET2
    summ = dict(sound100_min=[min(v["sound100"][i] for v in vs) for i in range(7)],
                sound100_mean=[round(float(np.mean([v["sound100"][i] for v in vs])), 1) for i in range(7)],
                short_total=int(sum(max(0, t - v["sound100"][i]) for v in vs for i, t in enumerate(T2["sound100"]))),
                cents_mean=[round(float(np.mean([v["cents"][i] for v in vs if v["cents"][i] is not None])), 1) for i in range(7)],
                capN2_mean=float(np.mean([v["capN2"] for v in vs])), capN4_mean=float(np.mean([v["capN4"] for v in vs])),
                dc_max=float(max(v["dc_max"] for v in vs)), loud_max=float(max(v["loud_max"] for v in vs)), n=len(vs))
    print("R9", json.dumps(summ))
    json.dump(dict(summary=summ, rows=out), open(os.path.join(HERE, "results", "review_v2_stub_R9.json"), "w"), indent=1)
