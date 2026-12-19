"""Can side branches (Yamaha 'branched tube' idea) shorten the resonator?
Vectorised transfer-matrix model. Main closed pipe + up to 2 closed side branches."""
import numpy as np, sys
from scipy.optimize import differential_evolution
import acoustics as A
RHO,C,ETA=A.RHO,A.C,A.ETA
f=np.linspace(150,1050,700); w=2*np.pi*f
TGT=116.5*np.arange(2,9)
def lossy(a):
    rv=a*np.sqrt(RHO*w/ETA); S=np.pi*a*a
    Zc=RHO*C/S*(1+0.369/rv-1j*0.369/rv); G=(w/C)*(1.045/rv+1j*(1+1.045/rv)); return Zc,G
def cyl(a,L):
    Zc,G=lossy(a); ch,sh=np.cosh(G*L),np.sinh(G*L)
    M=np.empty((len(w),2,2),complex); M[:,0,0]=ch;M[:,0,1]=Zc*sh;M[:,1,0]=sh/Zc;M[:,1,1]=ch; return M
def shunt(Z):
    M=np.zeros((len(w),2,2),complex); M[:,0,0]=1;M[:,1,1]=1;M[:,1,0]=1/Z; return M
def closed_tube_Z(a,L):
    Zc,G=lossy(a); return Zc/np.tanh(G*L)
MP=np.array([A.mouthpiece(wi) for wi in w])
def zin(x,nb):
    Lm=x[0]; a=4.75e-3
    # branches: (pos fraction, length, diameter)
    br=sorted([(x[1+3*i],x[2+3*i],x[3+3*i]) for i in range(nb)])
    T=MP.copy(); pos=0
    for fr,l,d in br:
        p=fr*Lm; T=T@cyl(a,p-pos); T=T@shunt(closed_tube_Z(d/2,l)); pos=p
    T=T@cyl(a,Lm-pos)
    # closed end with 3mm x 100mm bleed to ~free space (muffler ignored here)
    ab=1.5e-3; Sb=np.pi*ab**2
    Zb=(T[:,0,0]*0)  # placeholder
    Tb=cyl(ab,0.1); Zl=RHO*2e-4/Sb**2 + 0j
    ZL=(Tb[:,0,0]*Zl+Tb[:,0,1])/(Tb[:,1,0]*Zl+Tb[:,1,1])
    return (T[:,0,0]*ZL+T[:,0,1])/(T[:,1,0]*ZL+T[:,1,1])
def peaks(Z):
    m=np.abs(Z); i=np.where((m[1:-1]>m[:-2])&(m[1:-1]>m[2:]))[0]+1; return f[i],m[i]
TR=np.array([70,74,89,103,116,135,109])*1e6
def cost(x,nb,maxlen):
    tot=x[0]+sum(x[2+3*i] for i in range(nb))
    pf,pm=peaks(zin(x,nb))
    if len(pf)<3: return 1e6
    c=0
    for t,h in zip(TGT,TR):
        j=np.argmin(abs(pf-t)); cents=1200*np.log2(pf[j]/t)
        c+=(cents/10)**2 + 30*max(0,0.5-pm[j]/h)**2*10
    # spurious peaks (not within 60 cents of a target) that are strong
    for F,M in zip(pf,pm):
        if np.min(abs(1200*np.log2(F/TGT)))>80 and M>15e6: c+=20*(M/15e6)
    c+=200*max(0,tot-maxlen)**2*100
    return c
if __name__=="__main__":
    nb=int(sys.argv[1]); maxlen=float(sys.argv[2])
    b=[(0.2,1.5)]+[(0.02,0.98),(0.02,0.6),(4e-3,30e-3)]*nb
    r=differential_evolution(cost,b,args=(nb,maxlen),maxiter=150,popsize=20,seed=1,tol=1e-6,polish=False,workers=-1,updating='deferred')
    x=r.x; pf,pm=peaks(zin(x,nb))
    tot=x[0]+sum(x[2+3*i] for i in range(nb))
    print(f"nb={nb} maxlen={maxlen} cost={r.fun:.1f} total_len={tot:.3f} main={x[0]:.3f}")
    for i in range(nb): print(f"  branch at {x[1+3*i]*x[0]*1e3:.0f}mm len {x[2+3*i]*1e3:.0f}mm dia {x[3+3*i]*1e3:.1f}mm")
    for t,h in zip(TGT,TR):
        j=np.argmin(abs(pf-t)); print(f"  target {t:6.1f}: peak {pf[j]:6.1f} ({1200*np.log2(pf[j]/t):+4.0f}c) {pm[j]/1e6:4.0f}MΩ ({pm[j]/h:.2f}x tpt)")
    print("  all peaks:",np.round(pf).astype(int))
    print("  params:", np.round(x, 4).tolist())
