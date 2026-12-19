"""3D finite-volume hard-wall acoustic eigenproblem for device cavity/neck geometry.
The mouthpiece is a lumped compliance + mass, and outlet boundary has approximate end correction.
No viscothermal/mean-flow/lip or structural coupling. Cartesian stair-step surfaces.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
from pathlib import Path
import json,sys,time
from parallel import geom,rho,c,M_mp,V_mp
x=np.array(json.loads(Path(__file__).with_name('compact.json').read_text())['x'])
H,R,Vp,di,Li,do,Lo,V,Mi,Mo=geom(x)
gasket=.4
plenum=Vp*1e9/(np.pi*25.5**2)+gasket  # mm
z1=plenum
z2=z1+3
z3=z2+H+2*gasket
z4=z3+3
ang=np.deg2rad([0,120,240])
cent=np.c_[16*np.cos(ang),16*np.sin(ang)]
offset=4.5*np.c_[-np.sin(ang),np.cos(ang)]
ci=cent+offset
co=cent-offset
def solve(dx):
    t=time.time()
    xx=np.arange(-31+dx*.37,31,dx)
    yy=np.arange(-31+dx*.51,31,dx)
    cuts=np.unique(np.r_[0,z1,z2,z3,z4,z1+Li,z4-Lo])
    ze=np.concatenate([np.linspace(a,b,int(np.ceil((b-a)/dx))+1)[:-1] for a,b in zip(cuts[:-1],cuts[1:])]+[[z4]])
    zz=(ze[1:]+ze[:-1])/2
    dz=np.diff(ze)
    X,Y,Z=np.meshgrid(xx,yy,zz,indexing='ij',sparse=True)
    cavity=(Z>=z2)&(Z<z3)
    mask=((X*X+Y*Y)<25.5**2)&(Z<z1)
    for j in range(3):
        center=(X-cent[j,0])**2+(Y-cent[j,1])**2
        ri=(X-ci[j,0])**2+(Y-ci[j,1])**2
        ro=(X-co[j,0])**2+(Y-co[j,1])**2
        inz=(Z>=z1)&(Z<z1+Li[j])
        outz=(Z>=z4-Lo[j])&(Z<z4)
        free=(center<R[j]**2)&cavity&~((ri<(di[j]/2+1.45)**2)&inz)&~((ro<(do[j]/2+1.45)**2)&outz)
        mask=mask|free|((ri<(di[j]/2)**2)&inz)|((ro<(do[j]/2)**2)&outz)
    n=int(mask.sum())+1
    ids=np.full(mask.shape,-1,dtype=np.int32)
    ids[mask]=np.arange(1,n)
    rows=[];cols=[];vals=[]
    def add_edge(a,b,k):
        a=np.asarray(a,dtype=np.int32);b=np.broadcast_to(b,a.shape).astype(np.int32)
        k=np.broadcast_to(k,a.shape)
        rows.extend([a,b,a,b]);cols.extend([a,b,b,a]);vals.extend([k,k,-k,-k])
    # horizontal connections: face area/distance = dz; vertical use dx^2/dz
    dz3=np.broadcast_to(dz*1e-3,mask.shape)
    for axis in range(3):
        a=[slice(None)]*3;b=a.copy();a[axis]=slice(None,-1);b[axis]=slice(1,None)
        a=tuple(a);b=tuple(b)
        ok=mask[a]&mask[b]; aa=ids[a][ok]; bb=ids[b][ok]
        if axis<2:k=dz3[a][ok]
        else:k=np.broadcast_to((dx*1e-3)**2/(np.diff(zz)*1e-3),mask[a].shape)[ok]
        add_edge(aa,bb,k)
    # coupling to cup at 8 mm central port: total integrated inverse inertance rho/M
    port=(mask[:,:,0]) & ((xx[:,None]**2+yy[None,:]**2)<4**2)
    pids=ids[:,:,0][port]
    assert pids.size>0
    add_edge(pids,0,rho/M_mp/pids.size)
    # radiation-end length on downstream outlet apertures (flanged approx .82r)
    for j in range(3):
        omask=mask[:,:,-1]&(((xx[:,None]-co[j,0])**2+(yy[None,:]-co[j,1])**2)<(do[j]/2)**2)
        oids=ids[:,:,-1][omask]
        assert oids.size>0
        k=(dx*1e-3)**2/((dz[-1]/2+.82*do[j]/2)*1e-3)
        rows.append(oids);cols.append(oids);vals.append(np.full(len(oids),k))
    K=coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(n,n)).tocsc()
    C=np.r_[V_mp,np.broadcast_to((dx*1e-3)**2*dz*1e-3,mask.shape)[mask]]/c**2
    inv=diags(1/np.sqrt(C))
    A=(inv@K@inv).tocsc()
    print('grid',dx,'unknowns',n,'matrix nnz',A.nnz,flush=True)
    eigen,vec=eigsh(A,k=5,sigma=0,which='LM',tol=1e-7)
    f=np.sqrt(np.maximum(eigen,0))/(2*np.pi)
    weight=vec[0,:]**2
    res=dict(dx_mm=dx,unknowns=n,frequency_Hz=f.tolist(),cup_weight=weight.tolist(),air_voxels_volume_cm3=float(np.sum(C[1:])*c*c*1e6),seconds=time.time()-t)
    print(res,flush=True)
    return res
if __name__=='__main__':
    results=[]
    for dx in [float(v) for v in sys.argv[1:]] or [1.5,1.0]:
        results.append(solve(dx))
        Path('voxel_results.json').write_text(json.dumps(results,indent=2))
