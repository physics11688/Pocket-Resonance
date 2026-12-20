from r16c_compare import *
from statistics import median
data=json.loads((root/'r16c_compare.json').read_text())
noise=json.loads((root/'r16c_noise.json').read_text())
out={}
for name,model in models.items():
    d=data[name]
    detail=[]
    for i in (2,3,6,7,8):
        pairs=[(x,y) for k,x,y in zip(data['keys'],data['trumpet']['rows'],d['rows']) if k[0]==i]
        dt=[y[1]-x[1] for x,y in pairs if None not in x+y and max(abs(x[0]),abs(y[0]))<=100]
        detail.append([i,sum(y[0]!=None and abs(y[0])<=30 for _,y in pairs),len(dt),median(dt) if dt else None])
    sl=sum(all(v and abs(1200*np.log2(v/(116.5*i)))<100 for v,i in zip(pair,(3,k[-1]))) for pair,k in zip(d['sl'],data['slurs']))
    out[name]=dict(model=model,partial_hits_paired_delay=detail,slur=sl,hold=sum(v<=30 for v in d['h']),noise_max=max(noise[name]),noise_over=sum(v>-35 for v in noise[name]),dc=run(model,0,30681))
    print(name,detail,sl,out[name]['hold'])
(root/'r16c_summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
