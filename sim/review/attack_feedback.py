"""One-mass screening. Cup AC is total pressure fluctuation, not a separated reflection."""
import sys, json
from pathlib import Path
from multiprocessing import get_context
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import playing_resistance as P
import slotting_transient as ST
L=P.RL
fs=P.L.FS

def job(args):
    name,i,r,pm=args
    row=dict(name=name,partial=i,ratio=r,Pa=pm)
    res=L.simulate(name,116.5*i*r,pm,True,T=.55)
    if res is None or res[2]>L.QMAX or not np.isfinite(res[0]).all():
        return dict(row,status='invalid')
    p,u,_=res
    a=ST.analyze(p,pm,116.5*i)
    row.update(status=a['classification'],hz=a.get('f_Hz'))
    for label,left,right in [('early',20,40),('middle',60,100),('late',400,550)]:
        sl=slice(round(fs*left/1000),round(fs*right/1000))
        row[label]=[float(p[sl].std()),float(u[sl].mean()*1000)]
    # First three contiguous 10 ms windows after mouth pressure ramp.
    rms=p[882:].reshape(-1,441).std(axis=1)
    for threshold in (50,100):
        hits=np.flatnonzero(np.convolve((rms>=threshold).astype(int),np.ones(3),'valid')==3)
        row['t%d_ms'%threshold]=int(20+10*hits[0]) if len(hits) else None
    return row

if __name__=='__main__':
    assert fs==44100
    names=P.prepare(['c08_try_a2.json','c08_try_g4.json'])
    for n in names:
        L.Z[n+'_dc']=np.zeros(2)
        L.pt[n+'_dc']=L.pt[n]
    jobs=[(n,i,r,pm) for i in (2,3,4,5) for r in (.67,.72,.77,.82)
          for pm in (1000,2000,3000) for n in names+[k+'_dc' for k in names]]
    with get_context('fork').Pool(6) as pool:
        rows=pool.map(job,jobs)
    print(json.dumps(dict(windows=['cup AC RMS Pa','mean L/s'],rows=rows),allow_nan=False))
