import numpy as np
from acoustics import *
f=np.linspace(150,1000,1400); w=2*np.pi*f
target=116.5*np.arange(2,9)
P=dict(bore_d=9.5e-3,L=1.255,bleed_d=3e-3,bleed_L=0.10,U0=2e-4,ch_d=30e-3,ch_L=40e-3,out_d=2e-3,out_L=3e-3,n_out=4,end_d=15.8e-3,end_L=0.059,end_taper=0.02)
def at_targets(Z,U):
    pf,pm=peaks(f,Z); out=[]
    for t in target:
        i=np.argmin(abs(pf-t)); j=np.argmin(abs(f-pf[i])); out.append((pf[i],pm[i],U[j]))
    return out
Tz=[];Tu=[]
for wi in w:
    T,ZL,r=trumpet(wi); z,u=zin_and_uout(T,ZL); Tz.append(z);Tu.append(u)
tr=at_targets(np.array(Tz),np.array(Tu))
def show(name,p):
    Z=[];U=[]
    for wi in w:
        z,u=device(wi,p);Z.append(z);U.append(u)
    d=at_targets(np.array(Z),np.array(U))
    print(name, f"dP={dc_backpressure(p):.0f}Pa")
    for (ft,zt,ut),(fd,zd,ud) in zip(tr,d):
        print(f"  trumpet {ft:6.1f}Hz {zt/1e6:5.0f}MΩ SPL{spl_1m(ut,2*np.pi*ft):6.1f} | device {fd:6.1f}Hz {zd/1e6:5.0f}MΩ SPL{spl_1m(ud,2*np.pi*fd):6.1f}  diff {spl_1m(ud,2*np.pi*fd)-spl_1m(ut,2*np.pi*ft):6.1f} dB")
show("design",P)
show("closed (no bleed ~)",dict(P,bleed_d=0.3e-3,U0=1e-7))
show("U0=0.4L/s",dict(P,U0=4e-4))
show("no muffler (big outlet)",dict(P,ch_d=3.1e-3,ch_L=1e-3,out_d=3e-3,n_out=1,out_L=1e-4))
