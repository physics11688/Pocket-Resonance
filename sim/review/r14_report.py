from pathlib import Path
import json,math,statistics
a=json.loads(Path(__file__).with_name('r14_acoustic.json').read_text())
a['R14']=json.loads(Path(__file__).with_name('r14_plus.json').read_text())
def close(h,f):return bool(h and f and abs(1200*math.log2(h/f))<=30)
for n,b in list(a.items())[1:]:
    print(n,b['loud'],sum(all(close(h[0],f) for f in h[:3]) for h in b['sweeps']))
    for i in (2,3,7,8):
        g=[(r,x) for k,r,x in zip(a['keys'],a['trumpet']['rows'],b['rows']) if k[0]==i]
        dt=[x[1]-r[1] for r,x in g if None not in r+x and max(abs(x[0]),abs(r[0]))<=100]
        print(i,sum(x[0]!=None and abs(x[0])<=30 for r,x in g),len(dt),statistics.median(dt) if dt else None)
