from ts_hold import drift,root,json,math
from statistics import median
a=json.loads((root/'r8_branch_test.json').read_text())
a['R10']=json.loads((root/'r10_check.json').read_text())['rows']
a['R10F']=json.loads((root/'r10_flow.json').read_text())['rows']
a['R11']=json.loads((root/'r11_fit.json').read_text())['rows']
a['R11B']=json.loads((root/'r11b_fit.json').read_text())['rows']
for n in ('R10F','R11','R11B'):
    print(n)
    for i in (2,3,6,7,8):
        pairs=[(r,x) for k,r,x in zip(a['keys'],a['trumpet'],a[n]) if k[1]==i and r[0]!=None and abs(r[0])<=100]
        e=[x[0]-r[0] for r,x in pairs if x[0]!=None and abs(x[0])<=100]
        dt=[x[1]-r[1] for r,x in pairs if None not in (r[1],x[1]) and abs(x[0])<=100]
        print(i,len(pairs),len(e),sum(abs(v)<=10 for v in e),round(median(e),2) if e else None,median(dt) if dt else None)
    h=a[n][len(a['keys']):]
    print('drift', [round(drift(x),1) for x in h], 'return',sum(bool(x[-1] and x[0] and abs(1200*math.log2(x[-1]/x[0]))<=30) for x in h))
