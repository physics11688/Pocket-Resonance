"""A01: 3D finite-volume four-port forced acoustics, enriched modal reduction.

Reconstructs the earlier voxel geometry from final_design.json, without
the lumped MP or reactive outlet conditions inside the grid. Ports are
uniform normal velocity on the inlet and three outlet cross sections.
Wall losses are a stair-stepped surface approximation of Berggren et al.
(2018), Eq. (31); this is not full thermoviscous Navier-Stokes or a measured
impedance. Radiation is a single-port loading approximation; no external
mutual radiation, lip source, or flow noise. SI, exp(+j omega t).

Run: OPENBLAS_NUM_THREADS=1 python sim/review/a01_3d_ports.py --grids 1.5 1.0 0.85 --direct
"""
import argparse
import json
import time
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import eigsh, splu, LinearOperator
from scipy.signal import find_peaks
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
sys.path.insert(0, str(ROOT / "sim" / "review"))
import acoustics as ac
import physics_review as phys

RHO, C, ETA = 1.204, 343., 1.82e-5  # match original 3D A01
GAMMA, PR = 1.4, .71
MP_MASS, MP_VOLUME = 2600., 1.3e-6
F = np.arange(100., 1600.01, .5)
DESIGN = json.loads((ROOT / "prototypes/A01/simulation/final_design.json").read_text())["x"]


def shift_mask(mask, axis, step):
    """At each cell, return whether its neighbour in given direction exists."""
    out = np.zeros(mask.shape, bool)
    src = [slice(None)]*3
    dst = src.copy()
    if step == 1:
        src[axis], dst[axis] = slice(1, None), slice(None, -1)
    else:
        src[axis], dst[axis] = slice(None, -1), slice(1, None)
    out[tuple(dst)] = mask[tuple(src)]
    return out


def laplacian(n, edges):
    rows, cols, vals = [], [], []
    for a,b,k in edges:
        rows.extend([a,b,a,b]); cols.extend([a,b,b,a])
        vals.extend([k,k,-k,-k])
    return coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),
                      shape=(n,n)).tocsc()


def pairs(a, axis):
    s=[slice(None)]*3; t=s.copy()
    s[axis],t[axis]=slice(None,-1),slice(1,None)
    return tuple(s),tuple(t)


def geometry(dx):
    x=np.asarray(DESIGN)
    H,R,Vp=x[0],x[1:4],x[4]*1e-6
    di,Li,do,Lo=x[5:8],x[8:11],x[11:14],x[14:17]
    gasket=.4
    z1=Vp*1e9/(np.pi*25.5**2)+gasket
    z2=z1+3
    z3=z2+H+2*gasket
    z4=z3+3
    ang=np.deg2rad([0,120,240]); cent=np.c_[16*np.cos(ang),16*np.sin(ang)]
    offset=4.5*np.c_[-np.sin(ang),np.cos(ang)];ci=cent+offset;co=cent-offset
    xx=np.arange(-31+dx*.37,31,dx); yy=np.arange(-31+dx*.51,31,dx)
    cuts=np.unique(np.r_[0,z1,z2,z3,z4,z1+Li,z4-Lo])
    ze=np.concatenate([np.linspace(a,b,int(np.ceil((b-a)/dx))+1)[:-1]
                       for a,b in zip(cuts[:-1],cuts[1:])]+[[z4]])
    zz=(ze[1:]+ze[:-1])/2;dz=np.diff(ze)
    X,Y,Z=np.meshgrid(xx,yy,zz,indexing="ij",sparse=True)
    cavity=(Z>=z2)&(Z<z3)
    mask=((X*X+Y*Y)<25.5**2)&(Z<z1)
    for j in range(3):
        center=(X-cent[j,0])**2+(Y-cent[j,1])**2
        ri=(X-ci[j,0])**2+(Y-ci[j,1])**2
        ro=(X-co[j,0])**2+(Y-co[j,1])**2
        inz=(Z>=z1)&(Z<z1+Li[j]);outz=(Z>=z4-Lo[j])&(Z<z4)
        free=(center<R[j]**2)&cavity&~((ri<(di[j]/2+1.45)**2)&inz)&~((ro<(do[j]/2+1.45)**2)&outz)
        mask=mask|free|((ri<(di[j]/2)**2)&inz)|((ro<(do[j]/2)**2)&outz)
    n=int(mask.sum())
    ids=np.full(mask.shape,-1,dtype=np.int32);ids[mask]=np.arange(n)
    dxm=dx*1e-3;dzm=dz*1e-3
    volume=np.broadcast_to(dxm**2*dzm,mask.shape)[mask]
    faces=[np.broadcast_to(dxm*dzm,mask.shape)]*2+[np.broadcast_to(dxm**2,mask.shape)]
    dists=[dxm,dxm,np.diff(zz)*1e-3]
    edges=[]
    for axis in range(3):
        a,b=pairs(mask,axis);ok=mask[a]&mask[b]
        dist=np.broadcast_to(dists[axis],mask[a].shape)[ok]
        area=(faces[axis][a][ok]+faces[axis][b][ok])/2
        edges.append((ids[a][ok],ids[b][ok],area/dist))
    K=laplacian(n,edges)
    # Port planes and samples, physical at boundary; unknown at cell centre.
    ports=[]
    p0=mask[:,:,0]&((xx[:,None]**2+yy[None,:]**2)<4**2)
    p=np.zeros_like(mask);p[:,:,0]=p0;ports.append(p)
    for j in range(3):
        o=mask[:,:,-1]&(((xx[:,None]-co[j,0])**2+(yy[None,:]-co[j,1])**2)<(do[j]/2)**2)
        p=np.zeros_like(mask);p[:,:,-1]=o;ports.append(p)
    B=np.zeros((n,4)); area=[]
    for j,p in enumerate(ports):
        assert p.any()
        B[ids[p],j]=1/p.sum();area.append(float(p.sum()*dxm**2))
    area=np.array(area)
    # Half cell end extension, centre pressure -> physical aperture plane.
    end_mass=RHO*np.array([dzm[0],dzm[-1],dzm[-1],dzm[-1]])/2/area
    # Wall integrals of p*q and grad_t p * grad_t q, excluding port faces.
    # Staircase areas and only coplanar wall-face neighbours: not exact smooth geometry.
    wall_area=np.zeros(n); wall_edges=[]
    for axis in range(3):
        for step in (-1,1):
            wall=mask&~shift_mask(mask,axis,step)
            if axis==2:
                for p in (ports[:1] if step<0 else ports[1:]):wall &= ~p
            wall_area[ids[wall]] += faces[axis][wall]
            for tangent in range(3):
                if tangent==axis:continue
                a,b=pairs(mask,tangent);ok=wall[a]&wall[b]
                dist=np.broadcast_to(dists[tangent],wall[a].shape)[ok]
                surf=(faces[axis][a][ok]+faces[axis][b][ok])/2
                wall_edges.append((ids[a][ok],ids[b][ok],surf/dist**2))
    W=laplacian(n,wall_edges)
    return K,volume,B,area,end_mass,wall_area,W


def reduce_model(geo,nm):
    K,v,B,area,em,S,W=geo
    n=len(v); inv=1/np.sqrt(v); I=diags(inv)
    A=(I@K@I).tocsc()
    b=inv[:,None]*B
    fac=splu(A+eye(n,format="csc")) # shift -1 m^-2; handle Neumann nullspace
    op=LinearOperator(A.shape,matvec=fac.solve,dtype=np.float64)
    val,P=eigsh(A,k=nm,sigma=-1.,which="LM",OPinv=op,tol=1e-8)
    order=np.argsort(val);val=val[order];P=P[:,order]
    # Enrich with four static residual shapes: unresolved port-driven field.
    # Orthogonalise away all retained modes (including the constant one).
    rem=b-P@(P.T@b)
    residual=fac.solve(rem)
    residual-=P@(P.T@residual)
    U,s,_=np.linalg.svd(residual,full_matrices=False)
    keep=s>s.max()*1e-10
    P=np.column_stack([P,U[:,keep]])
    Q=inv[:,None]*P
    Ared=P.T@(A@P)
    Ared=(Ared+Ared.T)/2
    Mred=P.T@P
    Tred=Q.T@(S[:,None]*Q)
    Vred=Q.T@(W@Q)
    G=Q.T@B
    print(f"  modes {nm}+{int(keep.sum())}, cutoff {C*np.sqrt(max(val[-1],0))/(2*np.pi):.0f} Hz",flush=True)
    return dict(K=Ared,M=Mred,T=Tred,V=Vred,B=G,area=area,end_mass=em,
                eig_Hz=C*np.sqrt(np.maximum(val,0))/(2*np.pi),
                retained=nm,residuals=int(keep.sum()),
                volume_cm3=float(v.sum()*1e6),wall_area_cm2=float(S.sum()*1e4),ndof=n)


def radiation(w,a,flanged=True):
    # Silva et al. Eq 15. exp(+jwt), conjugated.
    beta,eta=(1.,.8216) if flanged else (.5,.6133)
    R=-(1+1j*w*a/C/(eta/beta))**(-2*eta**2/beta)
    return RHO*C/(np.pi*a*a)*(1+R)/(1-R)


def modal_matrix(red,w,wall_scale):
    k2=(w/C)**2
    dv=np.sqrt(2*ETA/(RHO*w))
    dt=dv/np.sqrt(PR)
    return red["K"]-k2*red["M"]+wall_scale*(1j-1)/2*(dv*red["V"]+k2*dt*(GAMMA-1)*red["T"])


def full_matrix(geo,w,wall_scale):
    K,v,B,area,em,S,W=geo
    k2=(w/C)**2;dv=np.sqrt(2*ETA/(RHO*w));dt=dv/np.sqrt(PR)
    return (K-diags(k2*v)+wall_scale*(1j-1)/2*(dv*W+diags(k2*dt*(GAMMA-1)*S))).tocsc()


def load_outputs(Z,w,area,mean=0.,flanged=True):
    # Approximate each exit independently. Linearised exit jet loss uses
    # equal mean flow allocation as a separate sensitivity, not a CFD result.
    zr=radiation(w,np.sqrt(area[1:]/np.pi),flanged)
    zr=zr+RHO*(mean/3)/area[1:]**2
    uout=np.linalg.solve(Z[1:,1:]+np.diag(zr),Z[1:,0])
    zin=Z[0,0]-Z[0,1:]@uout
    return zin,uout


def fourport(red,w,wall_scale):
    mat=modal_matrix(red,w,wall_scale)
    return 1j*w*RHO*(red["B"].T@np.linalg.solve(mat,red["B"]))+1j*w*np.diag(red["end_mass"])


def mp_lumped(w,z):
    return 1/(1j*w*MP_VOLUME/(RHO*C*C)+1/(z+1j*w*MP_MASS))


def mp_transfer(w):
    # Same explicit generic MP and receiver as Claude's a01_1d_review.py.
    # One dimensional only here; body itself is 3D.
    ac.RHO,ac.C,ac.ETA=RHO,C,ETA
    return ac.chain([ac.mouthpiece(w),ac.cone(w,.0044,.004, .002),ac.cyl(w,.004,.004)])


def curve(red,f,wall_scale,mean,flanged=True):
    w=2*np.pi*f
    z=np.empty_like(w,dtype=complex);out=np.empty((len(f),3),complex)
    for i,wi in enumerate(w):
        zz=fourport(red,wi,wall_scale)
        assert np.max(abs(zz-zz.T))<1e-6*max(np.max(abs(zz)),1.)
        z[i],out[i]=load_outputs(zz,wi,red["area"],mean,flanged)
    T=mp_transfer(w)
    zp,u=ac.zin_and_uout(T,z)
    # u=p_lips -> device inlet volume-velocity transfer.
    return z,mp_lumped(w,z),zp,out.sum(axis=1)*u


def peaks(f,z):
    ix,_=find_peaks(abs(z),prominence=.15e6)
    rows=[]
    for i in ix:
        thresh=abs(z[i])/np.sqrt(2);a=i;b=i
        while a>0 and abs(z[a])>thresh:a-=1
        while b<len(z)-1 and abs(z[b])>thresh:b+=1
        q=None
        if a<i<b and abs(z[a])<=thresh and abs(z[b])<=thresh:
            left=np.interp(thresh,abs(z[a:a+2]),f[a:a+2])
            right=np.interp(thresh,abs(z[b-1:b+1])[::-1],f[b-1:b+1][::-1])
            if right>left:q=float(f[i]/(right-left))
        rows.append(dict(f_Hz=float(f[i]),Z_MPa_s_m3=float(abs(z[i])/1e6),Q_3dB=q))
    return rows


def compare_direct(geo,red,freqs):
    K,v,B,area,em,S,W=geo
    rows=[]
    for f in freqs:
        w=2*np.pi*f
        mat=full_matrix(geo,w,1.)
        zfull=1j*w*RHO*(B.T@splu(mat).solve(B.astype(complex)))+1j*w*np.diag(em)
        zred=fourport(red,w,1.)
        zd,_=load_outputs(zfull,w,area,.0002)
        zr,_=load_outputs(zred,w,area,.0002)
        rows.append(dict(f_Hz=f,relative_fourport_error=float(np.linalg.norm(zred-zfull)/np.linalg.norm(zfull)),
                         relative_loaded_input_error=float(abs(zr-zd)/abs(zd))))
    return rows


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--grids",nargs="+",type=float,default=[1.5,1.0])
    parser.add_argument("--modes",type=int,default=32)
    parser.add_argument("--direct",action="store_true",help="coarsest grid sparse direct check")
    args=parser.parse_args()
    out=Path(__file__).parent
    res=dict(status="computed, not measured",rho=RHO,c=C,eta=ETA,grids=[])
    curves={}
    for dx in args.grids:
        start=time.time()
        print("grid",dx,flush=True)
        geo=geometry(dx)
        print("  dof",len(geo[1]),"port areas",geo[3]*1e6,flush=True)
        red=reduce_model(geo,args.modes)
        row={k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in red.items()
             if k not in ("K","M","T","V","B")}
        row["dx_mm"]=dx;row["port_area_mm2"]=(red["area"]*1e6).tolist()
        row["cases"]={}
        for name,scale,flow,flange in [
            ("radiation_only",0.,0.,True),
            ("wall_and_radiation",1.,0.,True),
            ("wall_radiation_mean_exit",1.,.0002,True),
            ("half_wall_loss",.5,.0002,True),
            ("double_wall_loss",2.,.0002,True),
            ("unflanged_exit",1.,.0002,False)]:
            zz,zl,zp,ur=curve(red,F,scale,flow,flange)
            row["cases"][name]=dict(device=peaks(F,zz),lumped_MP=peaks(F,zl),generic_MP=peaks(F,zp),
                                    min_Re_Z=float(np.min(zp.real)))
            if name in ("radiation_only","wall_radiation_mean_exit"):
                curves[(dx,name)]=(zz,zl,zp,ur)
            print(" ",name,[(p["f_Hz"],round(p["Z_MPa_s_m3"],1),None if p["Q_3dB"] is None else round(p["Q_3dB"],1)) for p in row["cases"][name]["generic_MP"]],flush=True)
        if args.direct and dx==args.grids[0]:
            row["direct_check"]=compare_direct(geo,red,[233.,349.5,466.,788.,977.,1200.])
            print("direct",row["direct_check"],flush=True)
            # On coarsest grid, verify reduced-order convergence with more modes.
            red2=reduce_model(geo,args.modes+16)
            _,_,zp2,_=curve(red2,F,1.,.0002)
            zp=curves[(dx,"wall_radiation_mean_exit")][2]
            row["modal_convergence"]=dict(modes=args.modes+16,
                complex_L2_relative=float(np.linalg.norm(zp2-zp)/np.linalg.norm(zp2)),
                generic_MP_peaks=peaks(F,zp2))
            print("convergence",row["modal_convergence"],flush=True)
        row["elapsed_s"]=time.time()-start
        res["grids"].append(row)
        (out/"a01_3d_ports_results.json").write_text(json.dumps(res,indent=2)+"\n")
        del geo,red
    # Compare independent 1D baseline, same air settings, with current 3D.
    import a01_1d_review as a1
    ac.RHO,ac.C,ac.ETA=RHO,C,ETA
    a1.RHO=RHO
    z1,_=a1.a01(2*np.pi*F)
    res["Claude_1D_same_air_peaks"]=peaks(F,z1)
    (out/"a01_3d_ports_results.json").write_text(json.dumps(res,indent=2)+"\n")
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True,layout="constrained")
    ax=axes[0];ax.plot(F,abs(z1)/1e6,label="Claude 1D, same air parameters",color="0.45",ls="--")
    for (dx,name),(zz,zl,zp,ur) in curves.items():
        if name!="wall_radiation_mean_exit":continue
        ax.plot(F,abs(zp)/1e6,label=f"3D {dx} mm, generic MP",lw=1.4)
        axes[1].plot(F,np.angle(zp,deg=True),label=f"3D {dx} mm, generic MP")
        if dx==args.grids[-1]:ax.plot(F,abs(zl)/1e6,label=f"3D {dx} mm, lumped MP",ls=":")
    for ax in axes:
        for fc in [788,977]:ax.axvline(fc,color="0.65",lw=.8,ls=":")
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("|Z| [MPa s/m³]")
    axes[0].set_title("A01 forced response: 3D body, approximate MP + boundary losses (not measured)")
    axes[1].set(xlabel="Frequency [Hz]",ylabel="Phase [deg]")
    fig.savefig(out/"a01_3d_ports.png",dpi=150)
    # Export finest-grid data for later lip-model comparison.
    z,zl,zp,ur=curves[(args.grids[-1],"wall_radiation_mean_exit")]
    np.savetxt(out/"a01_3d_ports_finest.csv",np.c_[F,z.real,z.imag,zl.real,zl.imag,zp.real,zp.imag,ur.real,ur.imag],
               fmt="%.10g",delimiter=",",header="frequency_Hz,body_Re,body_Im,lumpedMP_Re,lumpedMP_Im,genericMP_Re,genericMP_Im,outlet_U_per_input_pressure_Re,outlet_U_per_input_pressure_Im",comments="")
    print("Claude 1D peaks",res["Claude_1D_same_air_peaks"],flush=True)

if __name__=="__main__":
    main()
