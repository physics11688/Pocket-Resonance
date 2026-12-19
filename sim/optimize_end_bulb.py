import numpy as np
from scipy.optimize import minimize
from acoustics import *
f=np.linspace(150,1000,1400); w=2*np.pi*f
target=116.5*np.arange(2,9)
base=dict(bore_d=9.5e-3,L=1.38,bleed_d=3e-3,bleed_L=0.10,U0=2e-4,ch_d=30e-3,ch_L=40e-3,out_d=2e-3,out_L=3e-3,n_out=4,end_d=20e-3,end_L=0.06,end_taper=0.02)
def run(p):
    return np.array([device(wi,p)[0] for wi in w])
def score(p):
    Z=run(p); pf,pm=peaks(f,Z); e=[];h=[]
    for t in target:
        i=np.argmin(abs(pf-t)); e.append(1200*np.log2(pf[i]/t)); h.append(pm[i])
    return np.array(e),np.array(h)
def obj(x,bore):
    p=dict(base,bore_d=bore,L=x[0],end_d=x[1]*1e-3,end_L=x[2]*1e-3)
    if x[1]<bore*1e3 or x[2]<5 or x[1]>30: return 1e6
    e,h=score(p); return np.sum(e**2)
for bore in [9.5e-3,11e-3]:
    r=minimize(obj,[1.3,20,60],args=(bore,),method='Nelder-Mead',options=dict(maxiter=120,xatol=1e-3,fatol=1))
    x=r.x; p=dict(base,bore_d=bore,L=x[0],end_d=x[1]*1e-3,end_L=x[2]*1e-3)
    e,h=score(p)
    print(bore, np.round(x,3), np.round(e).astype(int), np.round(h/1e6).astype(int))
