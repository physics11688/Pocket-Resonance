"""Scenario only. Main path flight time, not pitch. SI except temperatures in C."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import expm

def cycle(device,n,room,flow,h,capacity,refresh,breath=34):
    # Equal length control volumes, gas + wall + exhaled gas tracer.
    x=(np.arange(n)+.5)/n
    if device:
        p=json.loads(Path(__file__).with_name('bore_balance.json').read_text())['validation']['results']['f']['design']['main']
        length=p[-1]
        r=np.interp(x,np.linspace(0,1,len(p)-1),p[:-1])*.001
    else:
        length=1.33
        s=x*length
        a=.47/((61/5.85)**(1/.75)-1)
        r=np.where(s<.86,np.interp(s,[0,.24],[.0046,.00585]),.061*(a/(a+length-s))**.75)
    dx=length/n
    vol=np.pi*r*r*dx
    area=2*np.pi*r*dx
    y=np.zeros(3*n+1);y[-1]=1
    rows=[]
    for on,times in [(True,[1,5,15,30]),(False,[40,60]),(True,[61,65,75,90])]:
        rate=flow/vol if on else np.zeros(n)
        hz=h if on else 4.
        k=0 if on else refresh
        M=np.zeros((len(y),len(y)))
        i=np.arange(n)
        for j,inlet in [(i,breath-room),(i+2*n,1)]:
            M[j,j]=-rate-k
            M[j[1:],j[:-1]]=rate[1:]
            M[j[0],-1]=rate[0]*inlet
        gain=hz*area/(1200*vol)
        M[i,i]-=gain
        M[i,i+n]=gain
        M[i+n,i]=hz/capacity
        M[i+n,i+n]=-(hz+8)/capacity
        for t in times:
            y=expm(M*(t-(rows[-1][0] if rows else 0)))@y
            temp=room+y[:n]
            assert temp.min()>=min(room,breath)-1e-7 and temp.max()<=max(room,breath)+1e-7
            ratio=np.mean(np.sqrt((273.15+room)/(273.15+temp)))
            rows.append([t,float(temp.mean()),float(y[2*n:3*n].mean()),float(1200*np.log2(1/ratio))])
    return dict(ml=float(vol.sum()*1e6),rows=rows)

if __name__=='__main__':
    out=[]
    for room in [10,20,30]:
        for flow,h,cap,k,n in [(.2,20,3000,.05,80),(.2,20,3000,.05,160),
                                (.1,20,3000,.05,80),(.3,20,3000,.05,80),
                                (.2,10,3000,.05,80),(.2,40,3000,.05,80),
                                (.2,20,1500,.05,80),(.2,20,6000,.05,80),
                                (.2,20,3000,0,80),(.2,20,3000,.2,80)]:
            t,f=[cycle(b,n,room,flow*.001,h,cap if b else 1500,k) for b in (False,True)]
            diff=np.array(f['rows'])[:,3]-np.array(t['rows'])[:,3]
            out.append(dict(room=room,Lps=flow,h=h,f_wall_capacity=cap,refresh=k,n=n,
                            trumpet=t,f=f,delta_cent=diff.tolist()))
    assert max(abs(row[-1]) for row in cycle(True,40,34,.0002,20,3000,.05)['rows'])<1e-8
    print(json.dumps(out,allow_nan=False))
