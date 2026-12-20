from ts_hold import drift,root,json,math
from statistics import median
a=json.loads((root/'r8_branch_test.json').read_text())
for n in ('trumpet','R8','R9'):
    print(n,a['loads'].get(n))
    for i in (2,3,6,7,8):
        pairs=[(r,x) for k,r,x in zip(a['keys'],a['trumpet'],a[n]) if k[1]==i and r[0]!=None and abs(r[0])<=100]
        e=[x[0]-r[0] for r,x in pairs if x[0]!=None and abs(x[0])<=100]
        dt=[x[1]-r[1] for r,x in pairs if None not in (r[1],x[1]) and abs(x[0])<=100]
        print(i,len(pairs),len(e),sum(abs(v)<=10 for v in e),round(median(e),2) if e else None,median(dt) if dt else None)
    h=a[n][len(a['keys']):]
    print('drift', [round(drift(x),1) for x in h], 'return',sum(bool(x[-1] and x[0] and abs(1200*math.log2(x[-1]/x[0]))<=30) for x in h))
