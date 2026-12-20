"""Compare only against successful reference notes, with separate full phrases."""
import json,math,sys,statistics
from pathlib import Path
def read(n):
    return json.loads(Path(__file__).with_name('probe_'+n+'.json').read_text())
def ok(a):
    return a[0]=='target'
def match(a,b):
    return ok(a) and ok(b) and abs(1200*math.log2(a[1]/b[1]))<=10
def minima(d):
    return [min((p for (i,r,p),a in d['attack'] if i==j and r==s and ok(a)),default=None)
            for j in (4,5,6) for s in (.76,.79,.84)]
if __name__=='__main__':
    ref=read('trumpet')
    for name in ['trumpet']+sys.argv[1:]:
        d=read(name)
        assert all([k for k,v in d[t]]==[k for k,v in ref[t]] for t in ref)
        hits=[(a,b) for (_,a),(_,b) in zip(ref['attack'],d['attack']) if ok(a)]
        pairs=[(a,b) for (_,a),(_,b) in zip(ref['slur'],d['slur'])]
        notes=[(x,y) for a,b in pairs for x,y in zip(a[1:],b[1:]) if ok(x)]
        print(name,dict(minPa=minima(d),starts=sum(match(*h) for h in hits),
             transitions=sum(match(*h) for h in notes),
             complete=sum(len(b)==5 and all(map(ok,b)) for _,b in pairs),
             complete_shared=sum(len(a)==len(b)==5 and all(map(ok,a+b)) for a,b in pairs),
             invalid=sum(not b for a,b in pairs)))
