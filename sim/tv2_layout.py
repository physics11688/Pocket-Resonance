"""Cross-section layout of the 7-run bundle (tv2.py) in a 66 mm body: runs are packed to one side so that the exhaust
chambers get one straight-sided region.  Each run k gets the largest bore radius it reaches (+ half of a shared wall).
Consecutive runs must be close enough for a U-bend (centre distance = 2 R_bend).  Geometry only, not CAD.
Usage: python3 tv2_layout.py <design.json> ...  -> y_cut, segment volume vs what the exhaust needs, bend radii, length check"""
import os, sys, json
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")   # the pool hangs with threaded BLAS
import numpy as np
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import tv2
W, RI, H = tv2.WALL, tv2.D_OUT / 2 - tv2.WALL, tv2.H_OUT - 2 * tv2.WALL


run_radii, exhaust_cc = tv2.run_radii, tv2.exhaust_cc
DM = 23.0     # largest centre distance of consecutive runs, mm


def _one(a):
    """one start: runs r placed under the line y = yc (minimised)."""
    r,s,adj=a
    n=len(r); r=np.array(r); W,RI=globals()["W"],globals()["RI"]; iu=np.triu_indices(n,1); need=(r[:,None]+r[None]+W)[iu]
    def f(z,mu):
        P=z[:-1].reshape(n,2); d=P[iu[0]]-P[iu[1]]; dd=np.sqrt((d*d).sum(1)+1e-12); u=d/dd[:,None]; yc=z[-1]; g=np.zeros_like(P); E=yc; gy=1.
        a=np.maximum(0,need-dd); E+=mu*np.sum(a*a); np.add.at(g,iu[0],-2*mu*a[:,None]*u); np.add.at(g,iu[1],2*mu*a[:,None]*u)
        R=np.sqrt((P*P).sum(1)+1e-12); a=np.maximum(0,R+r-RI); E+=mu*np.sum(a*a); g+=2*mu*a[:,None]*P/R[:,None]
        a=np.maximum(0,P[:,1]+r+W-yc); E+=mu*np.sum(a*a); g[:,1]+=2*mu*a; gy-=2*mu*a.sum()
        e=np.diff(P,axis=0); L=np.sqrt((e*e).sum(1)+1e-12); a=np.maximum(0,L-DM); E+=mu*np.sum(a*a); v=2*mu*a[:,None]*e/L[:,None]; g[1:]+=v; g[:-1]-=v
        for k in adj:      # these runs must touch the exhaust segment
            q=max(0.,yc-(P[k,1]+r[k]+W)); E+=mu*q*q; gy+=2*mu*q; g[k,1]-=2*mu*q
        return E,np.r_[g.ravel(),gy]
    rng=np.random.default_rng(s); z=np.r_[rng.uniform(-22,22,2*n),15.]
    for mu in (.1,1,10,100,1000): z=minimize(f,z,args=(mu,),jac=True,method='L-BFGS-B',options=dict(maxiter=600)).x
    return z[-1], f(z,1.)[0]-z[-1], z[:-1].reshape(n,2).tolist()


def solve(p, seeds=400, pool=4):
    from multiprocessing import Pool
    r = run_radii(p); n = len(r); r[0] = max(r[0], 5.9)      # receiver wall
    adj = [n - 1]                      # the last run opens into the exhaust; each branch foot sits on a run that touches it
    for x, l, d in tv2.branches(p):
        k = x * n; c = [int(k)] + ([round(k) - 1, round(k)] if abs(k - round(k)) < .15 else [])
        if n - 1 not in c: adj.append(min(c[0], n - 1))
    with Pool(pool) as q: R = q.map(_one, [(r.tolist(), s, adj) for s in range(seeds)], chunksize=8)
    R = [x for x in R if x[1] < 1e-3]
    if not R: return None
    yc, _, P = min(R, key=lambda x: x[0]); P = np.array(P); D = np.linalg.norm(np.diff(P, axis=0), axis=1)
    free = RI ** 2 * np.arccos(yc / RI) - yc * np.sqrt(RI ** 2 - yc ** 2)
    ends = [D[k] / 2 + max(r[k], r[k + 1]) for k in range(n - 1)]; bot = max(ends[0::2]); top = max(ends[1::2])
    Lfit = -tv2.REC + n * (H - top - bot) + np.sum(np.pi * D / 2) + top + (bot if n % 2 else top) + sum(2 * ((bot if k % 2 == 0 else top) - ends[k]) for k in range(n - 1))
    return dict(r=r.round(2).tolist(), P=P.round(3).tolist(), y_cut=round(yc, 2), bend_R=(D / 2).round(2).tolist(), L_fit=round(float(Lfit), 1), L=round(p["L_mm"], 1), seg_cc=round(free * H * 1e-3, 1), exhaust_cc=round(exhaust_cc(p), 1))


if __name__ == "__main__":
    for f in sys.argv[1:]:
        q = f if os.path.exists(f) else os.path.join(HERE, "results", f); print(os.path.basename(f), json.dumps(solve(json.load(open(q))["tv"])), flush=True)
