"""Claude cross-review: f vs ChatGPT J16-1 (trim16_-1) / high1 on feel_robust metrics, nominal + 4 printed copies (computed).
Usage: OPENBLAS_NUM_THREADS=1 python3 sim/review_joint_feel.py  (f = bore_balance screen f written to a JSON; edit path)"""
import sys,os;sys.path.insert(0,'/home/user/pocket-resonance/sim')
import numpy as np, feel_robust as FR
ds={}
for name,fn in [('f','/tmp/claude-0/s/576016542813/scratchpad/cg_f.json'),('J16','/home/user/pocket-resonance/sim/review/trim16_-1.json'),('high1','/home/user/pocket-resonance/sim/review/high1.json')]:
    rng=np.random.default_rng(1); b=FR.load(fn); ds[name+'_0']=b
    for i in range(4): ds[f'{name}_{i+1}']=FR.perturb(b,rng)
R=FR.feel_many(ds,4)
for k,v in R.items(): print(f"{k:8s} dc {v['dc_max']:.4f} loud {v['loud_max']:6.1f} onset {v['onset']} cap {v['cap2']:5.0f}/{v['cap4']:5.0f} fail {v['fail2']}/{v['fail4']}",flush=True)
