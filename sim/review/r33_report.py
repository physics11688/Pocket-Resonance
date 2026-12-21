from statistics import median
from pathlib import Path
import json
def within(vals,center,tol):
    return all(x is not None and abs(x-center)<=tol for x in vals)
for file in ('r33','r33_short','r33_low'):
    for job,(start,blocks) in json.loads(Path(__file__).with_name(file+'.json').read_text()):
        name,i,d,levels,frames,scale=job
        if not within(start,0,100):
            print(name,i,'no initial');continue
        center=median(start)
        limits=[]
        for tol in (30,100):
            limit=0
            for level,block in zip(levels,blocks):
                if level<limit or not within(block,center,tol):break
                limit=level
            limits.append(limit*d)
        print(name,i,d,round(center,1),limits,within(blocks[-1][-3:],center,10),
              [round(median(b[-2:])-center,1) if None not in b[-2:] else None for b in blocks[:2]])
