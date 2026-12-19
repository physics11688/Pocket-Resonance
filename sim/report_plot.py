import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, json, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from acoustics import *
D=json.load(open(os.path.join(ROOT, "cad/stl/design.json")))["params"]
f=np.linspace(60,1300,2200); w=2*np.pi*f
P=dict(bore_d=D["bore_d"]*1e-3,L=D["L_acoustic"]*1e-3,bleed_d=D["bleed_d"]*1e-3,bleed_L=D["bleed_L"]*1e-3,U0=2e-4,
       ch_d=2*D["cav_r"]*1e-3,ch_L=0.072,out_d=2.5e-3,out_L=2.5e-3,n_out=7,R_out=2e6,
       end_d=D["end_d"]*1e-3,end_L=D["end_L"]*1e-3,end_taper=D["end_taper"]*1e-3)
Tz=[];Tu=[]
for wi in w:
    T,ZL,_=trumpet(wi); z,u=zin_and_uout(T,ZL); Tz.append(z);Tu.append(u)
Tz,Tu=np.array(Tz),np.array(Tu)
res={}
for name,p in [("device (foam)",P),("device (no foam)",dict(P,R_out=0))]:
    Z=[];U=[]
    for wi in w:
        z,u=device(wi,p);Z.append(z);U.append(u)
    res[name]=(np.array(Z),np.array(U))
Zd=res["device (foam)"][0]
fig,ax=plt.subplots(2,1,figsize=(10,8))
ax[0].plot(f,np.abs(Tz)/1e6,label="trumpet (model)",color="#888")
ax[0].plot(f,np.abs(Zd)/1e6,label="practice device (model)",color="#c0392b")
for n in range(2,11): ax[0].axvline(116.5*n,color="#ddd",lw=.8,zorder=0)
ax[0].set_ylabel("|Z_in| at lips [MPa·s/m³]"); ax[0].legend(); ax[0].set_title("Input impedance (vertical lines: Bb harmonic series n=2..10)")
ax[1].plot(f,spl_1m(Tu,w),label="trumpet",color="#888")
for name,c in [("device (no foam)","#e59866"),("device (foam)","#c0392b")]:
    ax[1].plot(f,spl_1m(res[name][1],w),label=name,color=c)
ax[1].set_ylabel("SPL at 1 m [dB] (2 kPa in mouthpiece)"); ax[1].set_xlabel("Hz"); ax[1].legend()
ax[1].set_title("Radiated level, same mouthpiece pressure (linear model, wall vibration & jet noise ignored)")
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures/impedance_spl.png"),dpi=120)
# table
pf,pm=peaks(f,Tz); qf,qm=peaks(f,Zd)
print("n  trumpet Hz  MΩ | device Hz cents MΩ | SPL diff(foam)  (no foam)")
for n in range(2,10):
    t=116.5*n; i=np.argmin(abs(pf-t)); j=np.argmin(abs(qf-t))
    a=np.argmin(abs(f-pf[i])); b=np.argmin(abs(f-qf[j]))
    d1=spl_1m(res["device (foam)"][1][b],w[b])-spl_1m(Tu[a],w[a]); d2=spl_1m(res["device (no foam)"][1][b],w[b])-spl_1m(Tu[a],w[a])
    print(f"{n}  {pf[i]:7.1f} {pm[i]/1e6:5.0f} | {qf[j]:7.1f} {1200*np.log2(qf[j]/t):+5.0f} {qm[j]/1e6:4.0f} | {d1:6.1f} {d2:6.1f}")
print("low peaks device:", [round(x) for x in qf[qf<200]])
print("DC back pressure @0.2L/s: bleed %.0f Pa + foam %.0f Pa"%(dc_backpressure(P), P['R_out']*P['U0']))
