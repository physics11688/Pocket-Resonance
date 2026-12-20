"""R20 partial layout, terminal stub and four side branches."""
import r12_pack as g
from scipy.spatial import cKDTree
from r13_margin import run
import json
import numpy as np
from r20c_check import candidates,base19
for name,key in candidates.items():
    c=base19
    print(name)
    g.t=c['termination'].copy()
    g.p=c['main']
    g.length=g.p[-1]*1000
    p,length,t,wall,m=g.p,g.length,g.t,g.wall,{"stub_section":160}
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
        for idx,d,L in [[m['stub_section'],t['absorber_d_mm'],t['absorber_L_mm']]]+key:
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
            if idx<80:z=-z
            tube=helix(origin)+np.outer(rho,[np.cos(origin/q),np.sin(origin/q),0])+np.outer(z,[0,0,1])
            rad=d/2+wall+extra
            remote=abs(s-origin)>18
            gaps.append(float(np.min(cKDTree(xyz[remote]).query(tube)[0])-max(r)-rad))
            for path,radii in zip(pts[1:],rs[1:]):gaps.append(float(np.min(cKDTree(path).query(tube)[0])-max(radii)-rad))
            if fold and L>150:
                left=tube[u<=start]
                right=tube[u>=start+5*np.pi]
                gaps.append(float(np.min(cKDTree(left).query(right)[0])-2*rad))
            pts.append(tube);rs.append(np.full(len(u),rad))
        rr=np.concatenate(rs)[:,None]; x=np.vstack(pts)
        lo=np.min(x-rr,axis=0);hi=np.max(x+rr,axis=0)
        hi[2]=max(hi[2],chambers)
        return dict(radius=R,pitch=H,box=(hi-lo).round(3).tolist(),gaps=np.round(gaps,3).tolist(),height=float(xyz[-1,2]),turns=float(s[-1]/q/(2*np.pi)))
    options=[layout(R,H,extra=.25) for R in range(66,75,2) for H in range(21,31)]
    best=min((o for o in options if min(o['gaps'])>=1.5),key=lambda o:np.prod(o["box"]),default=None)
    if best is None:print("no fit");continue
    print(layout(best['radius'],best['pitch'],.25,.25))
