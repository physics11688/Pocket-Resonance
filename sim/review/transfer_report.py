from transfer_fit import root,json,np,ratio,base,gb
a=json.loads((root/'transfer_fit.json').read_text())
old=json.loads((root/'g_feedback.json').read_text())
check=json.loads((root/'g_check.json').read_text())
assert a['sweep_keys']==old['keys']==check['keys']
sweeps=dict(trumpet=old['trumpet'],DA23=old['DA23'],GB3=check['sweeps'],TF1=a['sweeps']['TF1'])
from transfer_fit import C
mid=json.loads((root/'transfer_mid.json').read_text())
a['starts']['TF2']=mid['starts']
sweeps['TF2']=mid['sweeps']
m=mid['TF2']
z=ratio(m)
a['loads']['TF2']=dict(mag=abs(z),phase=np.angle(z,deg=True),error=np.sqrt(np.mean(abs(z-1)**2)),
    Pa=[float(C.dc(np.array(m['main']),np.array(list(m['termination'].values())),q)) for q in (.0001,.0002,.0003)])
def near(v,t):return v is not None and abs(v)<=t
ref=a['starts']['trumpet']
print('Reference within 100 cents:',sum(near(v[0],100) for v in ref))
for n,rows in a['starts'].items():
    if n in check['validation']:
        assert a['keys']==[[i,*k] for i in range(2,7) for k in check['grid']]
        assert all(x[0]==y or abs(x[0]-y)<1e-6 for x,y in zip(rows,sum(check['validation'][n]['cents'],[])))
    print(n,'absolute hits', [sum(near(x[0],30) for x in rows[i:i+12]) for i in range(0,60,12)])
    if n!='trumpet':
        f=(116.5*np.arange(2,7)[:,None]+np.array([-9,-3,3,9])).ravel()
        z=ratio(dict(DA23=base,GB3=gb,TF1=a['TF1'],TF2=m)[n],f)
        l=a['loads'][n]
        print('load fit/check, G magnitude, phase, Pa',l['error'],np.sqrt(np.mean(abs(z-1)**2)),l['mag'][7],l['phase'][7],l['Pa'])
        pairs=[(r,x) for r,x in zip(ref,rows) if near(r[0],100)]
        same=[(r,x) for r,x in pairs if near(x[0],100)]
        dt=[x[1]-r[1] for r,x in same if r[1]!=None and x[1]!=None]
        print('signed median ms',np.median(dt))
        print('pitch within 10c and no more than 20ms late',sum(abs(x[0]-r[0])<=10 and None not in (x[1],r[1]) and x[1]-r[1]<=20 for r,x in same))
        print('same band, within 10c, timed, median absolute ms, within 20ms, both',len(same),
              sum(abs(x[0]-r[0])<=10 for r,x in same),len(dt),np.median(np.abs(dt)),sum(abs(v)<=20 for v in dt),
              sum(abs(x[0]-r[0])<=10 and None not in (x[1],r[1]) and abs(x[1]-r[1])<=20 for r,x in same))
    up=[r['hz'] for k,r in zip(old['keys'],sweeps[n]) if k[0]==3 and k[-1]==1]
    def ok(f,base):return bool(f and base and abs(1200*np.log2(f/base))<=30)
    print('G hold and return',sum(all(ok(f,h[0]) for f in h[:3]) for h in up),sum(ok(h[-1],h[0]) for h in up))
