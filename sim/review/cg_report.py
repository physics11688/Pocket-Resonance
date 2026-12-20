"""Reference matched error and signed low C-to-G timing in ms."""
from pathlib import Path
import json,statistics
for file,names in [('period_shift',['S0']),('cg_shift',['CG2p','half2','half4']),('cg4_shift',['CG4m'])]:
    rows={(n,p,u):v for (n,p,u),v in json.loads(Path(__file__).with_name(file+'.json').read_text())}
    for n in names:
        for m in ('period','fft30'):
            allerr=[];cg=[]
            for w in (-2,2.5,4):
                for p in (2000,4000):
                    for u in (True,False):
                        for j,(a,b) in enumerate(zip(rows['trumpet',p,u][m],rows[n+'_'+str(w),p,u][m])):
                            err=None if a is None or b is None else round(b-a)
                            if p==4000 and u and j==0:cg.append(err)
                            allerr.append(err)
            assert len(allerr)==24
            print(n,m,cg,allerr.count(None),round(statistics.mean(abs(x) for x in allerr if x!=None),1),max(abs(x) for x in allerr if x!=None))
