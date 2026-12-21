from r26 import *
from statistics import median
if __name__=='__main__':
    a=json.loads((root/'r26.json').read_text())['runs']
    ids=[j for j in range(36) if all(None not in rows[j] for rows in a.values())]
    print(len(ids))
    for n,rows in a.items():
        d=[rows[j][1]-a['trumpet'][j][1] for j in ids]
        print(n,sum(None not in x for x in rows[:36]),sum(abs(rows[j][1])<=30 for j in ids),sum(abs(x)<=30 for x in d),round(mean(map(abs,d)),2),median([v[0] for v in rows[24:30] if v[0]]))
    keys=[(3,p,r/100) for p in (2275,3375) for r in range(60,78,2)]
    out=dict(keys=keys)
    for n,m in [('trumpet',None),('F',modelsF['F']),('C22',c22)]:
        if m:init(n,m)
        with get_context('fork').Pool(6) as pool:out[n]=pool.map(slot,[(n,*q) for q in keys])
        print(n,out[n],flush=True)
    (root/'r27.json').write_text(json.dumps(out))
