from pathlib import Path
import json,sys
data=json.loads(Path(sys.argv[1]).read_text())
for i in range(0,len(data),2):
    (n,pm,up),x=data[i];(k,q,dn),y=data[i+1]
    assert (n,pm,True,False)==(k,q,up,dn)
    print(n,pm)
    for mode in x:
        a=x[mode]+y[mode]
        c=[min(2000,v) if v is not None else 2000 for v in a]
        print(mode,round(sum(c)),[None if v is None else round(v) for v in a[:2]+a[-2:]])
