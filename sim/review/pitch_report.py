"""Counts use every reference hit. Signed median uses same-register pairs only."""
import math,json,statistics
from pathlib import Path
d=json.loads(Path(__file__).with_name('pitch_priority.json').read_text())
hits=d.pop('hits')
for n,rows in d.items():
    total=0
    for i,note in enumerate(('C4','G4','C5','E5')):
        pairs=[(v,a) for ((j,p,r),v),a in zip(hits,rows) if j==i]
        errors=[1200*math.log2(a/v) for v,a in pairs if a and abs(1200*math.log2(a/(116.5*(i+2))))<=100]
        count=sum(abs(x)<=10 for x in errors)
        total+=count
        print(n,note,count,len(errors),len(pairs),round(statistics.median(errors),1) if errors else None)
    print('total',total,len(hits))
