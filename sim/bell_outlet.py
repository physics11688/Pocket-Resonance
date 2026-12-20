"""Small bell on the OUTLET (after the two chambers): loudness proxy and input-impedance change (computed, 1D).
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/bell_outlet.py  (design path inside; c11_feel_b snapshot)"""
import sys,os;sys.path.insert(0,'/home/user/pocket-resonance/sim')
import numpy as np, json, opt_c07_quiet as Q, opt_c08_lowres as C8, loud_proxy as LP, acoustics as A
d=json.load(open('/tmp/claude-0/s/576016542813/scratchpad/b_snap.json'))
p=np.array(d['main']); t=np.array(list(d['termination'].values())); C8.CH_R1=C8.CH_R2=50.
peaks=116.5*np.arange(2,9)
orig=C8.term_chain
def make(Db,Lb):
    def tc(w,t):
        T,a=orig(w,t)
        if Db<=0: return T,a
        # exponential-ish flare: 8 cones from a to Db/2 over Lb mm
        rs=a*(Db*5e-4/a)**(np.linspace(0,1,9)**2)
        seq=[T]+[A.cone(w,rs[i],rs[i+1],Lb*1e-3/8) for i in range(8)]
        return A.chain(seq),rs[-1]
    return tc
fl=LP.freqs(); m=Q.E.Model(fl); fz=np.arange(150,1500,.5); mz=Q.E.Model(fz)
base=None
for Db,Lb in [(0,0),(40,40),(60,60),(90,80),(120,100)]:
    C8.term_chain=make(Db,Lb)
    z,g=C8.evaluate(mz,p,t,n=160); zl,gl=C8.evaluate(m,p,t,n=160)
    pk=[abs(z[np.argmin(abs(fz-f)-0)]) for f in peaks]
    idx=[np.argmax(abs(z)*(abs(fz-f)<25)) for f in peaks]
    zp=np.array([abs(z[i]) for i in idx]); fp=np.array([fz[i] for i in idx])
    if base is None: base=(zp,fp)
    L3=LP.rel_dBA(fl,gl,m.gt,pm=3000.)
    print(f"bell Ø{Db}×{Lb}: loud3 max {max(L3):6.1f} dB(A)  peak |Z| change % {np.round(100*(zp/base[0]-1),1)}  peak shift cent {np.round(1200*np.log2(fp/base[1]),1)}")
