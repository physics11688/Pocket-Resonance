import numpy as np
from acoustics import *
f=np.linspace(150,1000,1400); w=2*np.pi*f
P=dict(bore_d=9.5e-3,L=1.255,bleed_d=3e-3,bleed_L=0.10,U0=2e-4,ch_d=30e-3,ch_L=40e-3,out_d=2e-3,out_L=3e-3,n_out=4,end_d=15.8e-3,end_L=0.059,end_taper=0.02)
Tu=[]
for wi in w:
    T,ZL,r=trumpet(wi); Tu.append(zin_and_uout(T,ZL)[1])
Tu=np.array(Tu); St=spl_1m(Tu,w)
def band(p,name):
    U=np.array([device(wi,p)[1] for wi in w]); S=spl_1m(U,w)
    # level difference at partial freqs
    idx=[np.argmin(abs(f-116.5*n)) for n in range(2,9)]
    extra=0.5*p.get('R_out',0)*0+ (p.get('R_out',0)*p['U0'])
    print(f"{name:38s} diff dB:", np.round(S[idx]-St[idx]).astype(int), f" max dev SPL {S.max():.0f}dB, R_out DC drop {extra:.0f}Pa")
band(dict(P,ch_d=3.1e-3,ch_L=1e-3,out_d=3e-3,n_out=1,out_L=1e-4),"no muffler")
band(P,"30x40 chamber, 4x2mm holes")
band(dict(P,ch_d=40e-3,ch_L=50e-3,out_d=1.5e-3,n_out=2),"40x50, 2x1.5mm")
for R in [1e6,2e6,4e6]:
    band(dict(P,ch_d=40e-3,ch_L=50e-3,out_d=6e-3,n_out=1,R_out=R),f"40x50, 6mm foam-filled R={R:.0e}")
