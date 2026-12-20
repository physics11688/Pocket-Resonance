"""Compare each matched low transition with trumpet. Failures reported separately."""
import json
from pathlib import Path
def read(name):return json.loads(Path(__file__).with_name(name+'.json').read_text())
def low(rows,method):
    d={}
    for (n,p,up),r in rows:
        d.setdefault(n,{})[p,up]=r[method][:2] if up else r[method][-2:]
    return {n:sum([v[p,u] for p in (2000,4000) for u in (True,False)],[]) for n,v in d.items()}
spectra=low(read('low_glide')+read('glide_more'),'fft30')
period=low(read('period_glide'),'period')
for n in period:
    for label,data in [('spectrum',spectra),('period',period)]:
        pairs=list(zip(data['trumpet'],data[n]))
        delta=[abs(a-b) for a,b in pairs if a is not None and b is not None]
        print(n,label,'matched',len(delta),'MAE',round(sum(delta)/len(delta),1) if delta else None,
              'ms', [None if x is None else round(x) for x in data[n]])
