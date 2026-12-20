import json, math, statistics
from pathlib import Path
root=Path(__file__).parent
a=json.loads((root/'g_feedback.json').read_text())
old=json.loads((root/'register_return.json').read_text())
assert old['keys']==a['keys']
def cents(x,y):
    return 1200*math.log2(x/y) if x else math.inf
for n in a['peaks_Hz_MPa_s_m3']:
    if n in old:
        assert old[n]==[row['hz'] for row in a[n]]
    for i in (2,3):
        rows=[r for k,r in zip(a['keys'],a[n]) if k[0]==i]
        assert len(rows)==18 and rows[::2]==[dict(r,hz=l['hz']) for l,r in zip(rows[::2],rows[1::2])]
        assert all(l['hz'][0]==r['hz'][0] for l,r in zip(rows[::2],rows[1::2]))
        err=[cents(r['hz'][0],116.5*i) for r in rows[::2]]
        print(n,i,'initial min/median/max, hits',*[round(fn(err),1) for fn in (min,statistics.median,max)],sum(abs(e)<=30 for e in err))
        print('median early/late',*[round(statistics.median(r[t][j] for r in rows[::2]),3) for t in ('early','late') for j in range(2)])
        for d in (0,1):
            traces=[r['hz'] for r in rows[d::2] if r['hz'][0]]
            print(('down','up')[d],'relative through 200, final relative, final absolute',
                  sum(all(abs(cents(x,h[0]))<=30 for x in h[:3]) for h in traces),
                  sum(abs(cents(h[-1],h[0]))<=30 for h in traces),
                  sum(abs(cents(h[-1],116.5*i))<=30 for h in traces))
