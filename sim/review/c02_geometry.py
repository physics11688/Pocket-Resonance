"""CAD-reconstruction and triangle scanline rasterization for C02.
Uses published centerline.csv (0.001 mm rounding), design.json and exact
sweep profile / bleed centerline from cad/cad_v02.py and cad/cad.py.
No CAD changes and no dependency on trimesh/manifold. Boolean UNION by
occupancy of the main, bleed, tip extension and chamber primitives.
All geometry coordinates in mm. This does not assert exact STL identity.
"""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
D=json.loads((ROOT/'cad/stl_v02/design.json').read_text())
P=D['params'];X=np.asarray(D['bore_x'])
CL=np.loadtxt(ROOT/'cad/stl_v02/centerline.csv',delimiter=',')
S,MAIN,MR=CL[:,0],CL[:,1:4],CL[:,4]
E=MAIN[-1];R=P['helix_R'];BR=X[-2]/2
# use actual centerline translation rather than rounded body height
SHIFT=MAIN[0,2]+P['rec_depth'];ZF=SHIFT-P['lid_plug']-P['ch_L'];ZT=ZF+P['ch_L'];ZI=MAIN[0,2]
theta=np.arctan2(E[1],E[0]);u=np.array([np.cos(theta),np.sin(theta),0.]);t=np.array([-np.sin(theta),np.cos(theta),0.])
start=E-t*MR[-1]*.5
RADIAL=R-P['bleed_helix_R'];rem=X[-1]-RADIAL
seg1=start-np.linspace(0,RADIAL,25)[:,None]*u
rise=ZF-BR-E[2]
sl=rise/np.sqrt(rem**2-rise**2);rb=P['bleed_helix_R'];db=rem/(rb*np.sqrt(1+sl**2))
tb=np.linspace(0,db,max(40,int(db/.05)))
seg2=np.c_[rb*np.cos(theta+tb),rb*np.sin(theta+tb),E[2]+rb*sl*tb]
BLEED=np.vstack([seg1,seg2[1:]]);BEND=BLEED[-1]
EXT=np.array([BEND,BEND+[0,0,2.]])

def teardrop(r,tip,n):
    extra=tip*(1-np.pi/4)/np.pi
    r=r/np.sqrt(1+extra);apex=r*(1+tip*(np.sqrt(2)-1));q=r/np.sqrt(2)
    a=2*np.pi*np.arange(n)/n;pts=np.c_[r*np.cos(a),r*np.sin(a)]
    if tip>0:
        m=(a>=np.pi/4)&(a<=np.pi/2);v=(a[m]-np.pi/4)/(np.pi/4)
        pts[m]=np.c_[(1-v)*q,(1-v)*q+v*apex]
        m=(a>np.pi/2)&(a<=3*np.pi/4);v=(a[m]-np.pi/2)/(np.pi/4)
        pts[m]=np.c_[-v*q,(1-v)*apex+v*q]
    return pts

def triangles(path,radii,n,tear=True):
    path=np.asarray(path);v=np.gradient(path,axis=0);v/=np.linalg.norm(v,axis=1)[:,None]
    ups=np.array([0.,0.,1.])-v*v[:,2,None];hz=np.linalg.norm(ups,axis=1)
    ok=np.flatnonzero(hz>1e-3)
    rings=[]
    for i,ti in enumerate(v):
        if hz[i]>1e-3:
            V=ups[i]/hz[i];tip=min(1.,hz[i]/np.sin(np.pi/4)) if tear else 0.
        else:
            if len(ok):
                V=ups[ok[np.argmin(abs(ok-i))]]/hz[ok[np.argmin(abs(ok-i))]]
                V=V-ti*np.dot(V,ti)
            else:V=np.cross(ti,[1.,0.,0.])
            V/=np.linalg.norm(V);tip=0.
        Nv=np.cross(V,ti);pr=teardrop(radii[i],tip,n)
        rings.append(path[i]+pr[:,0,None]*Nv+pr[:,1,None]*V)
    rr=np.array(rings);i=np.arange(n);j=(i+1)%n
    a,b=rr[:-1],rr[1:]
    z=np.concatenate([np.stack([a[:,i],b[:,j],b[:,i]],axis=2).reshape(-1,3,3),
                      np.stack([a[:,i],a[:,j],b[:,j]],axis=2).reshape(-1,3,3),
                      np.stack([np.broadcast_to(path[0],(n,3)),rr[0,j],rr[0,i]],axis=1),
                      np.stack([np.broadcast_to(path[-1],(n,3)),rr[-1,i],rr[-1,j]],axis=1)])
    return z

# Exactly reproduce the internal sweeps; the cavity is a 128-sided cylinder.
TRI_MAIN=triangles(MAIN,MR,P['seg'])
TRI_BLEED=triangles(BLEED,np.full(len(BLEED),BR),24)
TRI_EXT=triangles(EXT,np.full(2,BR),24,False)
# Proposed repair: a full-diameter vertical transfer hole, from one radius
# below the old endpoint to 2 mm above the floor. Preserves the source CAD.
EXT_FIXED=np.array([BEND-[0,0,BR], [BEND[0],BEND[1],ZF+2.]])
TRI_EXT_FIXED=triangles(EXT_FIXED,np.full(2,BR),24,False)

def ray_inside(tris,x,y,z):
    """Parity of intersections of x-directed rays through the polygonal solid.
    x,y,z coordinate arrays are sorted. Project triangles onto y-z, generate
    only candidate voxels in their bounding boxes, and XOR each crossing
    into a scanline prefix. Shift y/z by tiny deterministic amount to avoid
    projected edge/vertex degeneracies. Memory is O(triangles + grid).
    """
    a=tris[:,0];b=tris[:,1]-a;c=tris[:,2]-a
    den=b[:,1]*c[:,2]-b[:,2]*c[:,1]
    good=np.abs(den)>1e-12
    a,b,c,den,tris=a[good],b[good],c[good],den[good],tris[good]
    yz=tris[:,:,1:];mn=yz.min(axis=1);mx=yz.max(axis=1)
    y=y+1.73e-7;z=z+2.19e-7
    il=np.searchsorted(y,mn[:,0],side='left');ih=np.searchsorted(y,mx[:,0],side='right')
    jl=np.searchsorted(z,mn[:,1],side='left');jh=np.searchsorted(z,mx[:,1],side='right')
    ny=ih-il;nz=jh-jl;count=ny*nz
    ii=np.repeat(np.arange(len(count)),count)
    if not len(ii):return np.zeros((len(x),len(y),len(z)),bool)
    offset=np.arange(len(ii))-np.repeat(np.cumsum(count)-count,count)
    iy=il[ii]+offset//nz[ii];iz=jl[ii]+offset%nz[ii]
    dy=y[iy]-a[ii,1];dz=z[iz]-a[ii,2]
    w1=(dy*c[ii,2]-dz*c[ii,1])/den[ii];w2=(b[ii,1]*dz-b[ii,2]*dy)/den[ii]
    hit=(w1>=0)&(w2>=0)&(w1+w2<=1)
    ii,iy,iz,w1,w2=ii[hit],iy[hit],iz[hit],w1[hit],w2[hit]
    xc=a[ii,0]+w1*b[ii,0]+w2*c[ii,0]
    ix=np.searchsorted(x,xc,side='right')
    buf=np.zeros((len(x)+1,len(y),len(z)),np.uint8)
    np.bitwise_xor.at(buf,(ix,iy,iz),1)
    return np.bitwise_xor.accumulate(buf,axis=0)[:-1].astype(bool)

def cylinder(x,y,z):
    # regular polygon with ring vertices at theta multiples of 2pi/128,
    # same as trimesh.creation.cylinder (normal to z).
    xx=x[:,None];yy=y[None,:];ang=np.arctan2(yy,xx)
    step=2*np.pi/128
    phase=(ang+step/2)%step-step/2 # vertex angle wrap
    # supporting edge normal is at +step/2: distance to edge at theta
    rr=(P['ch_d']/2)*np.cos(step/2)/np.cos(step/2-np.abs(phase))
    return ((xx*xx+yy*yy)<rr*rr)[:,:,None]&((z[None,None,:]>ZF)&(z[None,None,:]<ZT))

def inside(x,y,z,parts=False,fixed=False):
    main=ray_inside(TRI_MAIN,x,y,z)
    bleed=ray_inside(TRI_BLEED,x,y,z)|ray_inside(TRI_EXT_FIXED if fixed else TRI_EXT,x,y,z)
    cav=cylinder(x,y,z)
    if parts:return main,bleed,cav
    return main|bleed|cav

def aperture(step=.05,fixed=False):
    """Area where bleed union actually crosses the cylindrical chamber floor.
    Sample just below/above (same x,y). CAD has no transition hole specified
    separately, so a small overlap can make an unexpected restriction."""
    xx=np.arange(-21+step*.31,21,step);yy=np.arange(-21+step*.57,21,step)
    z=np.array([ZF-.02,ZF+.02])
    b=ray_inside(TRI_BLEED,xx,yy,z)|ray_inside(TRI_EXT_FIXED if fixed else TRI_EXT,xx,yy,z)
    ca=(xx[:,None]**2+yy[None,:]**2)<21**2
    m=b[:,:,0]&b[:,:,1]&ca
    return float(np.sum(m)*step**2),np.c_[np.broadcast_to(xx[:,None],m.shape)[m],np.broadcast_to(yy[None,:],m.shape)[m]]

if __name__=='__main__':
    print('inlet, floor, top [mm]',ZI,ZF,ZT,'bleed end',BEND)
    for h in [.2,.1,.05,.025]:
        area,pts=aperture(h)
        print('fixed aperture',h,aperture(h,True)[0])
        print('floor area',h,area,'nominal',np.pi*BR**2,'points',len(pts), 'bounds', (pts.min(0),pts.max(0)) if len(pts) else None)
