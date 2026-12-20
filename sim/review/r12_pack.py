"""R11B layout feasibility only. Units mm. No acoustic equivalence assumed."""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
root=Path(__file__).parent
a=json.loads((root/'r11b_fit.json').read_text())
m=a['model']
p=m['main']
t=m['termination']
length=p[-1]*1000
wall=1.6
def layout(R,H,step=1.,extra=0,fold=False):
    # Helix pitch H. Arc length is the parameter throughout.
    b=H/(2*np.pi)
    q=np.hypot(R,b)
    s=np.linspace(0,length,int(np.ceil(length/step))+1)
    def helix(u):
        return np.stack([R*np.cos(u/q),R*np.sin(u/q),b*u/q],axis=-1)
    xyz=helix(s)
    r=np.interp(s,np.linspace(0,length,len(p)-1),p[:-1])+wall+extra
    # compare different turns only
    i,j=cKDTree(xyz).query_pairs(30,output_type='ndarray').T
    mask=abs(s[i]-s[j])>np.pi*q
    i,j=i[mask],j[mask]
    gap=np.min(np.linalg.norm(xyz[i]-xyz[j],axis=1)-r[i]-r[j],initial=5.)
    chambers=sum(t[k]*1000/(np.pi*50**2)+2*wall for k in ('chamber1_cc','chamber2_cc'))
    inner=R-max(r)-50-wall-extra
    gaps=[gap,inner]
    pts=[xyz];rs=[r]
    for idx,d,L in [a['key'],[m['stub_section'],t['absorber_d_mm'],t['absorber_L_mm']]]:
        origin=length*idx/160
        # radial run, 90 degree elbow then vertical downward
        u=np.linspace(0,L,int(np.ceil(L/step))+1)
        angle=np.clip((u-11)/8,0,np.pi/2)
        rho=np.minimum(u,11)+8*np.sin(angle)
        z=8*(np.cos(angle)-1)-np.maximum(u-11-4*np.pi,0)
        if fold and L>150:
            # 180 degree return bend in the radial plane, radius 5 mm
            start=11+4*np.pi+(L-11-4*np.pi-5*np.pi)/2
            v=np.maximum(u-start,0)
            theta=np.minimum(v/5,np.pi)
            rho+=5*(1-np.cos(theta))
            z+=v-5*np.sin(theta)+np.maximum(0,v-5*np.pi)
        tube=helix(origin)+np.outer(rho,[np.cos(origin/q),np.sin(origin/q),0])+np.outer(z,[0,0,1])
        rad=d/2+wall+extra
        remote=abs(s-origin)>18
        gaps.append(float(np.min(cKDTree(xyz[remote]).query(tube)[0])-max(r)-rad))
        if len(pts)>1:gaps.append(float(np.min(cKDTree(pts[1]).query(tube)[0])-max(rs[1])-rad))
        if fold and L>150:
            left=tube[u<=start]
            right=tube[u>=start+5*np.pi]
            gaps.append(float(np.min(cKDTree(left).query(right)[0])-2*rad))
        pts.append(tube);rs.append(np.full(len(u),rad))
    rr=np.concatenate(rs)[:,None]; x=np.vstack(pts)
    lo=np.min(x-rr,axis=0);hi=np.max(x+rr,axis=0)
    hi[2]=max(hi[2],chambers)
    return dict(radius=R,pitch=H,box=(hi-lo).round(3).tolist(),gaps=np.round(gaps,3).tolist(),height=float(xyz[-1,2]),turns=float(s[-1]/q/(2*np.pi)))
if __name__=='__main__':
    report=[]
    for fold in (False,True):
        rows=[layout(R,H,extra=.25,fold=fold) for R in range(64,83,2) for H in range(19,36)]
        valid=[v for v in rows if min(v['gaps'])>=1.5]
        best=min(valid,key=lambda v:np.prod(v['box']))
        checks=[layout(best['radius'],best['pitch'],h,.25,fold) for h in (1,.5,.25)]
        assert min(checks[-1]['gaps'])>1
        report.append(dict(fold=fold,valid=len(valid),checks=checks))
        print(checks[-1])
    (root/'r12_pack.json').write_text(json.dumps(report,indent=2))
