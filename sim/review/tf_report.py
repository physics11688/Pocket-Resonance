from pathlib import Path
import json,math,statistics
root=Path(__file__).parent
a=json.loads((root/'tf_variants.json').read_text())
a.update(json.loads((root/'tf_final.json').read_text()))
def target(x):return x[0]!=None and abs(x[0])<=100
def close(f,g):return bool(f and g and abs(1200*math.log2(f/g))<=30)
for n in ('trumpet','TF1','TS1','TS2'):
    assert len(a[n])==len(a['keys'])+len(a['sweeps'])
    for i in (2,3):
        pairs=[(k,r,x) for k,r,x in zip(a['keys'],a['trumpet'],a[n]) if k[1]==i and target(r)]
        good=[(k,r,x) for k,r,x in pairs if target(x) and abs(x[0]-r[0])<=10]
        dt=[x[1]-r[1] for k,r,x in good if None not in (r[1],x[1])]
        traces=[h for k,h in zip(a['sweeps'],a[n][len(a['keys']):]) if k[1]==i]
        print(n,i,'eligible, matched, timed, median delay, late >20ms, hold, return',
              len(pairs),len(good),len(dt),statistics.median(dt),sum(t>20 for t in dt),
              sum(all(close(f,h[0]) for f in h[:3]) for h in traces),sum(close(h[-1],h[0]) for h in traces))
        print('miss/late',[k for k,r,x in pairs if (k,r,x) not in good or None in (r[1],x[1]) or x[1]-r[1]>20])
