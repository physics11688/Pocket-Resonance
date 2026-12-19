import numpy as np
from scipy.linalg import eigh
from scipy.optimize import differential_evolution
from scipy.signal import find_peaks
import json
from pathlib import Path
rho=1.204; c=343.; mu=1.82e-5; gamma=1.4; Pr=.71
mm=1e-3
M_mp=2600.; V_mp=1.3e-6
targets=np.array([230,345,465])
# x = [H, R1,R2,R3, plenumV, d_in1..3, L_in1..3, d_out1..3, L_out1..3]
# chamber cylinders spaced on a 16mm radius; inlet tubes project in cavity; outlet tubes project outside.
# The common (input) plenum has ~5-10cc. All passages are >= 5mm diameter.
def geom(x):
    H=x[0]; R=np.array(x[1:4]); Vp=x[4]*1e-6
    di=np.array(x[5:8]); Li=np.array(x[8:11])
    do=np.array(x[11:14]); Lo=np.array(x[14:17])
    V=(np.pi*R**2*H-np.pi*(di/2+1.45)**2*(Li-3)-np.pi*(do/2+1.45)**2*(Lo-3))*1e-9
    Mi=rho*(Li+.85*di)*mm/(np.pi*(di*mm/2)**2)
    Mo=rho*(Lo+.85*do)*mm/(np.pi*(do*mm/2)**2)
    return H,R,Vp,di,Li,do,Lo,V,Mi,Mo
def modes(x,M=M_mp,V0=V_mp):
    H,R,Vp,di,Li,do,Lo,V,Mi,Mo=geom(x)
    C=np.r_[V0,Vp,V]/(rho*c*c)
    mat=np.zeros((5,5))
    def add(a,b,m):
        mat[a,a]+=1/m
        if b is not None:
            mat[b,b]+=1/m; mat[a,b]-=1/m; mat[b,a]-=1/m
    add(0,1,M)
    for j in range(3):
        add(1,j+2,Mi[j]);add(j+2,None,Mo[j])
    w,vec=eigh(mat,np.diag(C))
    f=np.sqrt(w)/(2*np.pi)
    weight=vec[0,:]**2; weight/=weight.sum()
    return f,weight
def loss(x):
    H,R,Vp,di,Li,do,Lo,V,Mi,Mo=geom(x)
    if np.any(V<3e-6):return 1e8
    f,w=modes(x)
    pair=np.maximum(0,np.array([R[0]+R[1],R[1]+R[2],R[2]+R[0]])-25.1) # at least 2.6mm wall
    # min participation for 3 lower modes
    # high penalty for weakly observable low modes
    pen=np.sum(np.maximum(0,.015-w[:3])**2)*80000
    mismatch=np.sum(np.log(f[:3]/targets)**2)*10000
    fit=np.maximum(0,4.5+np.maximum(di,do)/2+1.45+.6-R)
    gap=np.maximum(0,np.maximum(Li,Lo)-3+5-H)
    overlap=np.maximum(0,(di+do)/2+2*1.45+.6-9.0)*np.maximum(0,(Li+Lo-6)-H)
    return mismatch+pen+np.sum(pair**2)*1e3+np.sum(fit**2)*1000+np.sum(gap**2)*1000+np.sum(overlap**2)*1000+.05*H+.0008*np.sum(Li+Lo)
bounds=[(25,55)]+[(10,13.5)]*3+[(6,12)]+[(4.5,7)]*3+[(3,34)]*3+[(4.5,7)]*3+[(3,34)]*3
if __name__=='__main__':
    sol=differential_evolution(loss,bounds,seed=44,popsize=13,maxiter=520,polish=True,tol=1e-6)
    x=np.round(sol.x,1)
    print('objective',sol.fun,'x',x,'f,weight',modes(x),'V',geom(x)[7]*1e6)
    data=dict(x=x.tolist(),f_Hz=modes(x)[0].tolist(),weights=modes(x)[1].tolist(),V_cm3=(geom(x)[7]*1e6).tolist())
    Path('compact.json').write_text(json.dumps(data,indent=2))
