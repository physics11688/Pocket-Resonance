from low_pair import F,root,json,np
import opt_c08_lowres as C
old=json.loads((root/'g_feedback.json').read_text())
s=json.loads((root/'g_screen.json').read_text())
freq=116.5*np.arange(2,7)
ref=F.L.impedance('trumpet',freq)
print('DC Pa at 0.1/0.2/0.3 L/s; Z magnitude ratio and phase difference degrees at harmonics 2-6')
q=[.0001,.0002,.0003]
print('trumpet',np.round([C.R.trumpet(v) for v in q],2))
for n,a in dict(DA23=json.loads((root/'DA23.json').read_text()),GF1=old['GF1_geometry'],**s['models']).items():
    ratio=F.EV.z_of(F._file(a,n),freq)/ref
    p=np.array(a['main'])
    t=np.array(list(a['termination'].values()))
    print(n,np.round([C.dc(p,t,v) for v in q],2),abs(ratio).round(2),np.angle(ratio,deg=True).round(1))

b=json.loads((root/'g_check.json').read_text())
assert b['keys']==old['keys']
for n in ['DA23','GF1',b['best']]:
    for i in (2,3):
        rows=b['sweeps'] if n==b['best'] else old[n]
        up=[r['hz'] for k,r in zip(b['keys'],rows) if k[0]==i and k[-1]==1]
        def ok(f,base):
            return bool(f and base and abs(1200*np.log2(f/base))<=30)
        print(n,i,'up 200, return after 600',sum(all(ok(f,h[0]) for f in h[:3]) for h in up),
              sum(ok(h[-1],h[0]) for h in up))
