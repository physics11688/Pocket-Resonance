import sys
import json,statistics
from pathlib import Path
d=json.loads(Path(__file__).with_name(sys.argv[1]).read_text())
keys=d.pop('keys')
for col in range(3):
    ix=[i for i,v in enumerate(d['trumpet']) if v[col]!=None]
    for n,rows in d.items():
        valid=[i for i in ix if rows[i][col]!=None]
        lag=[rows[i][col]-d['trumpet'][i][col] for i in valid]
        print(col,n,len(valid),len(ix),'all',sum(v[col]!=None for v in rows),
              'paired median/max delay',statistics.median(lag),max(lag),'within 20',sum(abs(x)<=20 for x in lag))
        if col==1:print([(keys[i],rows[i][col]) for i in ix if rows[i][col]==None or rows[i][col]-d['trumpet'][i][col]>40])
