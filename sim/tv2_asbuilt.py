"""Design + layout + CAD report -> as-built design (true bend positions/radii, true chamber volumes), re-evaluated (computed).
Usage: python3 tv2_asbuilt.py <design.json> <layout.json> <report.json> <out design.json>"""
import sys, json, os
import numpy as np
import tv2, tv2_ls as S, tv2_bend_fem as BF


def asbuilt(p, lay, rep):
    q = dict(p, bends=[list(map(float, b)) for b in BF.spans(np.array(lay["z"]), int(p["runs"]))]); q["c0_cc"], q["c1_cc"] = map(float, rep["chambers_cc"]); return q


def metrics(p):
    pk, h = S.T.peaks(tv2.evaluate(S.T.M, p)[0]); g = np.zeros(len(S.T._LF)); g[S.T._IDX] = tv2.evaluate(S.T._LW, p)[1]
    return dict(cents=(1200 * np.log2(pk / S.T.PT)).round(1).tolist(), dh=(h - S.T.HT).round(2).tolist(), ratio=[round(float((tv2.trumpet(q)[0] + tv2.dc(p, q)) / sum(tv2.trumpet(q))), 3) for q in tv2.QS], loud=round(float(max(max(S.FR.LP.rel_dBA(S.T._LF, g, S.T._LM.gt, pm=q)) for q in (3000., 5000.))), 1))


if __name__ == "__main__":
    d, lay, rep = (json.load(open(f if os.path.exists(f) else os.path.join(tv2.HERE, "results", f))) for f in sys.argv[1:4]); q = asbuilt(d["tv"], lay, rep); print("nominal ", metrics(d["tv"])); print("as built", metrics(q)); json.dump(dict(model="tv2", status="computed; as-built bends and chamber volumes of " + os.path.basename(sys.argv[1]), tv=q), open(sys.argv[4], "w"), indent=1)
