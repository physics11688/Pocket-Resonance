"""Held-out check: capped slur metric under +-5 % blowing-pressure jitter, trumpet vs f vs c11_feel_b (computed). Edit the f path."""
import sys;sys.path.insert(0,'/home/user/pocket-resonance/sim')
import numpy as np, feel_robust as FR, lip_sim as L, counterfactual_band as CF, slot_metric as S
from multiprocessing import Pool
L._Z['trumpet']=np.fft.irfft(S.impedances()['trumpet'],L.NFFT)[:L.NFFT//2]
for k,fn in [('f','/tmp/claude-0/s/576016542813/scratchpad/cg_f.json'),('b','c11_feel_b.json')]:
    L._Z[k]=np.fft.irfft(FR.EV.z_of(FR._file(FR.load(fn),k),FR._F),L.NFFT)[:L.NFFT//2]
pms=[base*s for base in (2000.,4000.) for s in (.95,.975,1.,1.025,1.05)]
jobs=[(k,pm,up) for k in ('trumpet','f','b') for pm in pms for up in (True,False)]
with Pool(4) as p: R=p.map(CF.job,jobs,chunksize=1)
for k in ('trumpet','f','b'):
    for base in (2000.,4000.):
        v=[FR.capped(R,k,pm) for pm in pms if abs(pm/base-1)<.1]
        print(k,int(base),'capped',[int(x) for x in v],'mean',int(np.mean(v)))
