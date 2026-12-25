"""Feel metrics of one design straight from the nonlinear lip model, plus a
print-tolerance Monte Carlo (computed: 1D + one-mass lip; not measured).

feel(design) -> dict:
  onset[7]   from-rest onsets /30 per note (onset_scan.py protocol)
  settle2/4  glide settle total ms at 2 / 4 kPa (eval_c06 / counterfactual_band)
  fail2/4, held2/4  slur failures / partials held in the glide
  dc_max     max static drop ratio incl. MP re trumpet+MP, 0.1-0.5 L/s
  loud_max   loud_proxy max dB(A) re trumpet (3 and 5 kPa, conservative)
perturb(design, rng): FDM-like errors -- all diameters get one common offset
  U(-0.1,+0.1) mm plus N(0,0.05) mm each; lengths N(0,0.5) mm; volumes N(0,1 %).

Usage: OPENBLAS_NUM_THREADS=1 python3 sim/feel_robust.py <result.json|abs path> [n_mc]
"""
import os, sys, json, tempfile, copy
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "review"))
import lip_sim as L, loudness_a as LA, counterfactual_band as CF, loud_proxy as LP
import opt_c07_quiet as Q7, eval_c06 as EV
import resistance_check as RC
import slur_transitions as T

CAP = 2000.0


def capped(R2, k, pm):
    """Sum over the 12 slur transitions of min(settle, CAP) ms; a transition that
    fails or never settles counts CAP (eval_c06's settle_total skips those)."""
    tot = 0.0
    for r in R2:
        if r[0] == k and r[1] == pm:
            for x in T.transitions(r[4], r[2]):
                tot += min(x['settle_ms'], CAP) if x['ok'] and x['settle_ms'] is not None else CAP
    return tot

RAT = (0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1)
TMP = tempfile.mkdtemp(prefix="feel_")
_F = np.fft.rfftfreq(L.NFFT, 1 / L.FS); _F[0] = 0.5


def load(x):
    if isinstance(x, dict):
        return x
    p = x if os.path.isabs(x) else os.path.join(HERE, "results", x)
    return json.load(open(p))


def _file(d, tag):
    fn = os.path.join(TMP, tag + ".json"); json.dump(d, open(fn, "w")); return fn


def _onset(a):
    k, n = a; t = LA.TARGETS[n]; c = 0
    for pm in (3000., 5000., 7000.):
        for r in RAT:
            p, _ = L.simulate(k, t * r, pm); f0, rms, _ = L.analyse(p, pm)
            c += rms > 50 and abs(1200 * np.log2(max(f0, 1) / t)) < 50
    return k, n, int(c)


def static(d, tag):
    ev, dc = Q7.load(_file(d, tag))
    qs = np.arange(1, 6) * 1e-4
    dcr = max((RC.mp(q) + dc(q)) / (RC.mp(q) + RC.trumpet(q)) for q in qs)
    if d.get("model") == "tv2":      # bends counted on both sides (CFD-calibrated, tv2.py)
        import tv2; dcr = tv2.dc_ratio(d["tv"])
    fl = LP.freqs(); m = Q7.E.Model(fl); g = ev(m)[1]
    loud = max(max(LP.rel_dBA(fl, g, m.gt, pm=3000.)), max(LP.rel_dBA(fl, g, m.gt, pm=5000.)))
    return float(dcr), float(loud)


def feel_many(designs, pool, glide=True):
    """designs: dict tag -> design dict.  Returns tag -> metrics."""
    out = {}
    for tag, d in designs.items():
        fn = _file({k: v for k, v in d.items() if k != "_warp_cents"}, tag)
        # optional "_warp_cents": all resonances moved by that many cents
        # (3D shift / printing error), Z_w(f) = Z(f / 2^(c/1200))
        sc = 2 ** (d.get("_warp_cents", 0.0) / 1200)
        L._Z[tag] = np.fft.irfft(EV.z_of(fn, _F / sc), L.NFFT)[: L.NFFT // 2]
        dcr, loud = static(d, tag)
        out[tag] = dict(dc_max=dcr, loud_max=loud)
    jobs = [(k, n) for k in designs for n in range(7)]
    gj = [(k, pm, up) for k in designs for pm in (2000., 4000.) for up in (True, False)] if glide else []
    # pool workers are forked per call so they see the new L._Z
    with Pool(pool) as p:
        R1 = p.map(_onset, jobs, chunksize=1)
        R2 = p.map(CF.job, gj, chunksize=1) if gj else []
    for k in designs:
        out[k]["onset"] = [c for kk, n, c in sorted(R1) if kk == k]
        for pm in ((2000., 4000.) if glide else ()):
            s = CF.summarise(R2, k, pm); i = int(pm / 1000)
            out[k][f"settle{i}"] = s["settle_total_ms"]; out[k][f"fail{i}"] = s["slur_fail"]
            out[k][f"held{i}"] = s["partials_held"]; out[k][f"cap{i}"] = capped(R2, k, pm)
    return out


def perturb(d, rng):
    if d.get("model") == "trumpet_ref":   # no geometry to perturb
        return copy.deepcopy(d)
    if d.get("model") == "bellbox":   # same print tolerances; screen resistance +-10 % (1 sigma)
        d = copy.deepcopy(d); off = rng.uniform(-0.1, 0.1); p = d["bb"]
        for k in list(p):
            if k.endswith("_d_mm") or k == "mouth_mm":
                p[k] += off + rng.normal(0, 0.05)
            elif k.endswith("_L_mm") and k != "tune_L_mm":
                p[k] += rng.normal(0, 0.5)
            elif k.endswith("_cc"):
                p[k] *= 1 + rng.normal(0, 0.01)
            elif k[0] == "d" and k[1:].isdigit():   # bore radius offsets: half the diameter tolerance
                p[k] += (off + rng.normal(0, 0.05)) / 2
            elif k[0] == "r" and k[1:].isdigit():
                p[k] *= 1 + rng.normal(0, 0.1)
        p["tune_L_mm"] = p.get("tune_L_mm", 0.0) + rng.normal(0, 0.5)
        return d
    if d.get("model") in ("tv", "tv2"):   # plan T: same print tolerances; bore radii a* get half the diameter error
        d = copy.deepcopy(d); off = rng.uniform(-0.1, 0.1); p = d["tv"]
        for k in list(p):
            if k.endswith("_d_mm") or (k[0] == "b" and k[1:-1].isdigit() and k[-1] == "d"):
                p[k] += off + rng.normal(0, 0.05)
            elif k[0] == "a" and k[1:].isdigit():
                p[k] += (off + rng.normal(0, 0.05)) / 2
            elif k.endswith("_L_mm") or (k[0] == "b" and k[1:-1].isdigit() and k[-1] == "L"):
                p[k] += rng.normal(0, 0.5)
            elif k.endswith("_cc"):
                p[k] *= 1 + rng.normal(0, 0.01)
            elif k[0] == "t" and k[2:] == "_d":
                p[k] += off + rng.normal(0, 0.05)
            elif k[0] == "t" and k[2:] == "_L":
                p[k] += rng.normal(0, 0.5)
            elif k[0] == "r" and k[1:].isdigit():
                p[k] *= 1 + rng.normal(0, 0.1)
        p["L_mm"] += rng.normal(0, 0.5)
        return d
    d = copy.deepcopy(d); off = rng.uniform(-0.1, 0.1)
    main = np.array(d["main"], float)
    main[:-1] += (off + rng.normal(0, 0.05, len(main) - 1)) / 2   # radii (mm): half the diameter error
    d["main"] = main.tolist(); t = d["termination"]
    for k in list(t):
        if k.endswith("_d_mm"):
            t[k] += off + rng.normal(0, 0.05)
        elif k.endswith("_L_mm"):
            t[k] += rng.normal(0, 0.5)
        elif k.endswith("_cc"):
            t[k] *= 1 + rng.normal(0, 0.01)
    return d



# ---- v2 metrics (after ChatGPT's tracker/boundary findings, worklog 2026-12-20) ----
# sound100: starts within +-100 cents of the intended partial (30 per note);
# cents: median pitch of those starts minus the trumpet's median (same settings);
# capN: capped slur settle scored with ChatGPT's 30 ms autocorrelation tracker
# (review/period_glide.periodic, imported).  Reference values: review_onset_pitch.json,
# review_period_cap.json.
TRUMPET2 = dict(sound100=[10, 9, 10, 8, 10, 8, 8],
                med=[38.21, 71.16, 23.78, 10.34, 24.20, 47.87, 47.82], capN2=3180, capN4=4965)
PG = None


def _pg():
    global PG
    if PG is None:
        sys.path.insert(0, os.path.join(HERE, "review")); cwd = os.getcwd()
        os.chdir(os.path.join(HERE, "review"))
        try:
            import period_glide as _P
        finally:
            os.chdir(cwd)
        PG = _P
    return PG


def _onset2(a):
    k, n = a; t = LA.TARGETS[n]; cs = []
    for pm in (3000., 5000., 7000.):
        for r in RAT:
            p, _ = L.simulate(k, t * r, pm); f0, rms, _ = L.analyse(p, pm)
            c = 1200 * np.log2(max(f0, 1) / t)
            if rms > 50 and abs(c) < 100:
                cs.append(float(c))
    return k, n, cs


def _glide2(a):
    k, pm, up = a
    p, flt = CF.G.simulate_glide(k, pm, up)
    tr = T.transitions(PG.periodic(p, flt), up)
    return k, pm, sum(min(x["settle_ms"], CAP) if x["ok"] and x["settle_ms"] is not None else CAP for x in tr)


def feel_many2(designs, pool):
    """v2 metrics: dc_max, loud_max, sound100[7], cents[7] (None if silent), capN2, capN4."""
    _pg(); out = {}
    for tag, d in designs.items():
        fn = _file({k: v for k, v in d.items() if k != "_warp_cents"}, tag)
        sc = 2 ** (d.get("_warp_cents", 0.0) / 1200)
        L._Z[tag] = np.fft.irfft(EV.z_of(fn, _F / sc), L.NFFT)[: L.NFFT // 2]
        dcr, loud = static(d, tag)
        out[tag] = dict(dc_max=dcr, loud_max=loud, sound100=[0] * 7, cents=[None] * 7, capN2=0.0, capN4=0.0)
    jobs = [(k, n) for k in designs for n in range(7)]
    gj = [(k, pm, up) for k in designs for pm in (2000., 4000.) for up in (True, False)]
    with Pool(pool) as p:
        R1 = p.map(_onset2, jobs, chunksize=1)
        R2 = p.map(_glide2, gj, chunksize=1)
    for k, n, cs in R1:
        out[k]["sound100"][n] = len(cs)
        out[k]["cents"][n] = float(np.median(cs) - TRUMPET2["med"][n]) if cs else None
    for k, pm, v in R2:
        out[k][f"capN{int(pm / 1000)}"] += float(v)
    return out

TRUMPET = dict(onset=[7, 1, 7, 7, 8, 6, 5], settle2=1615, settle4=2225)

if __name__ == "__main__":
    base = load(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    rng = np.random.default_rng(1)
    ds = {"nominal": base}
    ds.update({f"mc{i}": perturb(base, rng) for i in range(n)})
    R = feel_many(ds, os.cpu_count())
    for k, v in R.items():
        print(f"{k:8s} dc {v['dc_max']:.4f} loud {v['loud_max']:6.1f} onset {v['onset']} "
              f"settle {v['settle2']:5.0f}/{v['settle4']:5.0f} capped {v['cap2']:5.0f}/{v['cap4']:5.0f} fail {v['fail2']}/{v['fail4']} held {v['held2']}/{v['held4']}")
