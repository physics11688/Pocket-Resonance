"""Env: DCT / DCW resistance target (%) and weight, HW weight of the peak heights, LAY start layout.
Pitch polish on the printed s1 layout (computed): walls stay (bore radius <= s1 + UPW), only sizes change; chambers rebuilt as 3D ports.
Usage (cd sim): python3 tv2_polish.py . m0 "[0,0,0,0,0,-3]" .03 u2   -> results/tv2_m0.json, results/layout_tv2_m0.json"""
import os,sys,json; os.environ.setdefault("OPENBLAS_NUM_THREADS","1"); os.environ["POLISH"]=".2"
sys.path[:0]=['.','../cad']; import numpy as np, tv2, tv2_ease as E, tv2_tune as T, tv2_layout3d as Q
from scipy.optimize import lsq_linear
O,name=sys.argv[1:3]; add=np.array(json.loads(sys.argv[3])); UPW=float(sys.argv[4]); src=sys.argv[5]; L=json.load(open(f"results/layout_tv2_{os.environ.get('LAY','s1')}.json")); s1=json.load(open('results/tv2_s1.json'))['tv']; p=json.load(open(f'results/tv2_{src}.json'))['tv']; dr={k:s1[k] for k in ('drain_bore','drain_c1')}
S=[i for i,k in enumerate(E.K) if k!='L_mm']; KS=[E.K[i] for i in S]; WS=E.WV[S]; tgt=E.met(p); tgt[:6]+=add; tgt[6]=min(tgt[6],float(os.environ.get('DCT','8.9'))); tgt[7]=min(tgt[7],-52.2)
Lt=Q.path(np.array(L['z']),8,np.array([.5]))[1]; q=dict(p,L_mm=float(Lt)); v0=np.array([p[k] for k in KS]); hi=np.array([s1[k]+(UPW if k[0]=='a' else 0. if k in('t1_d','t2_d') else 9.) for k in KS]); lo=np.array([p[k]-(.5 if k[0]=='a' else 9.) for k in KS])
hi[KS.index('t1_L')]=s1['t1_L']+.5; hi[KS.index('t2_L')]=s1['t2_L']+.3; lo[KS.index('t2_L')]=s1['t2_L']-.5
for k,h in zip(KS,hi): q[k]=min(q[k],float(h))
for it in range(8):
    base={a:b for a,b in q.items() if a not in T.FIX and a[:5]!='drain'}
    for _ in range(2):
        s=T.same(base,L); e=s[2]['tubes_ext'][2]; miss=tv2.branches(base)[0][1]-(e[1]-e[0]+4)
        if miss>.2: base['b0x']+=miss/base['L_mm']
    lay=dict(L,tubes_ext=s[2]['tubes_ext'],margins=s[1]); full=it in (0,4,7)
    if full: j=T.judge((base,lay,-17.2)); q=dict(j[1],**dr); PT={k:v for k,v in q.items() if k in T.FIX or k in('c0_cc','c1_cc')}
    else: q=dict(base,**PT,**dr)
    y=E.met(q)
    if full: print(name,it,y[:8].round(1),y[8:].round(2),'target',tgt[:6].round(1),'miss',round(miss,2),{a:round(b,2) for a,b in s[1].items()},flush=True)
    if full: json.dump(dict(model='tv2',status='computed; candidate',tv=q,m=j[2]),open(f'results/tv2_{name}.json','w')); json.dump(lay,open(f'results/layout_tv2_{name}.json','w'))
    if it==7: break
    J=np.array([(E.met(E.dec(q,.2*np.eye(len(E.K))[i]))-y)/.2 for i in S]).T; w=np.r_[np.ones(6),float(os.environ.get('DCW','3')),1,float(os.environ.get('HW','4'))*np.ones(6)]; er=tgt-y; er[6:8]=np.minimum(er[6:8],0); v=np.array([q[k] for k in KS]); A=np.vstack([J*w[:,None],.35*np.eye(len(S))]); b=np.r_[er*w,.35*(v0-v)/WS]
    x=lsq_linear(A,b,bounds=(np.maximum((lo-v)/WS,-2)-1e-6,np.minimum((hi-v)/WS,2)+1e-6)).x; q.update({k:float(a) for k,a in zip(KS,v+x*WS)})
