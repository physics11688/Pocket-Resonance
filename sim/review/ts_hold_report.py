import json,math,statistics
from pathlib import Path
root=Path(__file__).parent
a=json.loads((root/'ts_hold_reference.json').read_text())
b=json.loads((root/'ts_hold_eval.json').read_text())
a[b['name']]=b['rows']
c=json.loads((root/'ts_hold_load.json').read_text())
a[c['name']]=c['rows']
def ok(h,z):
    return bool(h and z and abs(1200*math.log2(h/z))<=30)
for n in ('trumpet','TS2',b['name'],c['name']):
    assert len(a[n])==len(a['keys'])==122
    for i in range(2,7):
        rows=[(r,x) for k,r,x in zip(a['keys'],a['trumpet'],a[n]) if k[1]==i and not k[-1]]
        pairs=[(r,x) for r,x in rows if r[0]!=None and abs(r[0])<=100]
        matches=[(r,x) for r,x in pairs if x[0]!=None and abs(x[0]-r[0])<=10]
        dt=[x[1]-r[1] for r,x in pairs if None not in (x[1],r[1]) and x[0]!=None and abs(x[0])<=100]
        print(n,i,'absolute, reference eligible, within 10, timed, median ms, late',
              sum(x[0]!=None and abs(x[0])<=30 for r,x in rows),len(pairs),len(matches),len(dt),statistics.median(dt) if dt else None,sum(v>20 for v in dt))
    for label,hs in [('profiles',a[n][57:70:2]),('extra',a[n][106:])]:
        print(label,len(hs),'hold, return',sum(all(ok(x,h[0]) for x in h[:3]) for h in hs),sum(ok(h[-1],h[0]) for h in hs))
print(b['static'])
print(c['static'])
for n in ('trumpet','TS2',b['name'],c['name']):
    print(n,'extra holds',[i for i,h in enumerate(a[n][106:]) if all(ok(x,h[0]) for x in h[:3])])
