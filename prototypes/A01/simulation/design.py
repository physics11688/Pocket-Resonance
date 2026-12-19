import numpy as np
from scipy.linalg import eigh
from scipy.optimize import differential_evolution
from scipy.signal import find_peaks
import json
from pathlib import Path
rho=1.204; c=343.0; mu=1.82e-5; gamma=1.4; Pr=.71
mm=1e-3
# x: chamber heights (mm), neck diameters (mm), neck physical lengths (mm)
# first chamber has no projecting neck; 2nd and 3rd have 3 mm floor + internal projection
# outlet tube built on cap, 3 mm floor + outside extension.
M_mp=2600.0
V_mp=1.3e-6
ID=40
floor=3.0
wall=2.0
targets=np.array([230,345,465])
def geometry(x):
    h=np.array(x[:3]); d=np.array(x[3:6]); L=np.array(x[6:9])
    A=np.pi*(d*mm/2)**2
    V=np.pi*(ID*mm/2)**2*(h*mm)
    # intruding tubes in second and third cavity, including tube lumen (not part of cavity volume)
    V[1:]-=np.pi*((d[:2]/2+wall)*mm)**2*((L[:2]-floor)*mm)
    eff=(L+0.85*d)*mm # two approx unflanged/flanged combined end corrections, heuristic
    mass=rho*eff/A
    return h,d,L,V,mass
def modes(x, M=M_mp, V0=V_mp):
    h,d,L,V,mass=geometry(x)
    C=np.r_[V0,V]/(rho*c*c)
    mat=np.zeros((4,4))
    for i,m in enumerate(np.r_[M,mass]):
        mat[i,i]+=1/m
        if i<3:
            mat[i+1,i+1]+=1/m; mat[i,i+1]-=1/m; mat[i+1,i]-=1/m
    w,vec=eigh(mat,np.diag(C))
    freq=np.sqrt(w)/(2*np.pi)
    # residue weights at pressure input node, relative fraction among modes
    weight=vec[0,:]**2; weight/=weight.sum()
    return freq,weight
def obj(x):
    h,d,L,V,mass=geometry(x)
    pen=np.maximum(0,L[:2]-floor+5-h[1:]).sum()*10
    # enforce at least 5mm clearance of tubes to chamber tops
    if np.any(V<=0): return 1e6
    f,w=modes(x)
    # target 3 lowest; ensure meaningful participation
    mismatch=np.sum((np.log(f[:3]/targets))**2)*10000
    participation=np.maximum(0,0.008-w[:3])
    penalty=np.sum(participation**2)*30000
    # mildly favor compact and higher diameters
    compact=.006*(sum(h)+L[2])
    return mismatch+pen+penalty+compact
# restrict max 40mm bore, cavity heights; 5mm air passages or larger
bounds=[(10,32)]*3+[(5,10)]*3+[(3.2,28)]*2+[(3.2,23)]
if __name__=='__main__':
  sol=differential_evolution(obj,bounds,seed=420,popsize=14,maxiter=420,polish=True,tol=1e-8)
  x=np.round(sol.x,1); print(sol.fun,x,geometry(x),modes(x)); print('pen',obj(x))
  data=dict(x=x.tolist(),h=x[:3].tolist(),d=x[3:6].tolist(),L=x[6:9].tolist(),V_cm3=(geometry(x)[3]*1e6).tolist(),frequencies_Hz=modes(x)[0].tolist(),weights=modes(x)[1].tolist(),model='lossless lumped chain with estimated mouthpiece mass and cup')
  Path('design.json').write_text(json.dumps(data,indent=2))
