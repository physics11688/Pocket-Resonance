"""C02 actual-CAD geometric screening and 3D cut-cell pressure FV.
Existing geometry has a nearly closed bleed outlet: by default analyse the
proposed full-diameter terminal extension (separate, not overwritten CAD).
No actual mouthpiece measurement, turbulence, full viscothermal NS or SPL.
The full 3D pressure field is resolved; thin boundary losses approximated
by local hydraulic radius in swept ducts. Series jet R at chamber floor.
"""
import sys,json,time,argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix,diags,eye
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh,splu,LinearOperator
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import c02_geometry as G
ROOT=G.ROOT;sys.path.insert(0,str(ROOT/'sim'))
import acoustics as A
import opt_v02_bore as O
RHO,C,ETA=A.RHO,A.C,A.ETA
GAMMA,PR=1.4,.71
F=np.arange(100.,1100.01,.5)
Q=.0002
X=G.X
OUT=Path(__file__).resolve().parent

def lap(n,ii,jj,g):
    return coo_matrix((np.r_[g,g,-g,-g],(np.r_[ii,jj,ii,jj],np.r_[ii,jj,jj,ii])),shape=(n,n)).tocsr()

def split_axis(lo,hi,step,cuts=()):
    points=np.r_[lo,cuts,hi];points=np.unique(points)
    return np.concatenate([np.linspace(a,b,int(np.ceil((b-a)/step))+1)[:-1] for a,b in zip(points[:-1],points[1:])]+[[hi]])

def samples(e,m):
    return (e[:-1,None]+np.diff(e)[:,None]*(np.arange(m)+.5)/m).ravel()

def geometry(h,m=3,fixed=True,offset=0.):
    # align chamber floor, ceiling and MP cap to faces. Planar xy box.
    xe=split_axis(-46.21+offset,46.81+offset,h);ye=split_axis(-46.43+offset,46.57+offset,h)
    ze=split_axis(0.,G.ZT,h,[G.ZF,G.ZI])
    ex=[xe,ye,ze]
    xc,yc,zc=[(e[1:]+e[:-1])/2 for e in ex]
    dx,dy,dz=[np.diff(e) for e in ex]
    nx,ny,nz=map(len,(xc,yc,zc))
    xs,ys,zs=[samples(e,m) for e in ex]
    occ=G.inside(xs,ys,zs,fixed=fixed)
    vfrac=occ.reshape(nx,m,ny,m,nz,m).mean(axis=(1,3,5));del occ
    raw_mask=vfrac>0
    # Sample face area at actual cell faces, not by staircase voxel surface.
    # Tiny positive shift avoids a vertex exactly on the ray. The chamber
    # floor is strict in cylinder() so opening there is the bleed only.
    ax=G.inside(xe,ys,zs,fixed=fixed).reshape(nx+1,ny,m,nz,m).mean(axis=(2,4))
    ay=G.inside(xs,ye,zs,fixed=fixed).reshape(nx,m,ny+1,nz,m).mean(axis=(1,4))
    az=G.inside(xs,ys,ze,fixed=fixed).reshape(nx,m,ny,m,nz+1).mean(axis=(1,3))
    izf=int(np.argmin(abs(ze-G.ZF)));izi=int(np.argmin(abs(ze-G.ZI)))
    # Jet resistance applied at the feed aperture crossing the chamber floor.
    core=(xc[:,None]**2+yc[None,:]**2)<(G.P['ch_d']/2)**2
    nominal=np.pi*G.BR**2
    floor_area=float(np.sum(az[:,:,izf]*dx[:,None]*dy[None,:]*core))
    # Face samples for entrance (just inside its planar cap) and lid.
    on=G.ray_inside(G.TRI_MAIN,xs,ys,np.array([G.ZI-1e-4]))[:,:,0]
    inlet_area=on.reshape(nx,m,ny,m).mean(axis=(1,3))*dx[:,None]*dy[None,:]
    xx,yy=np.meshgrid(xs,ys,indexing='ij')
    disk_area=[]
    for r in [10.,G.P['ch_d']/2]:
        p=(xx**2+yy**2)<r*r
        disk_area.append(p.reshape(nx,m,ny,m).mean(axis=(1,3))*dx[:,None]*dy[None,:])
    ids=np.full(raw_mask.shape,-1,dtype=np.int32);ids[raw_mask]=np.arange(raw_mask.sum())
    ij=[];ji=[];gvals=[];jet=[]
    for a,af in enumerate([ax,ay,az]):
        sa=[slice(None)]*3;sb=sa.copy();sf=sa.copy()
        sa[a]=slice(None,-1);sb[a]=slice(1,None);sf[a]=slice(1,-1)
        sa,sb,sf=tuple(sa),tuple(sb),tuple(sf)
        ff=af[sf];ok=(ff>0)&raw_mask[sa]&raw_mask[sb]
        if a==0:
            area=dy[None,:,None]*dz[None,None,:];dist=np.diff(xc)[:,None,None]
        elif a==1:
            area=dx[:,None,None]*dz[None,None,:];dist=np.diff(yc)[None,:,None]
        else:
            area=dx[:,None,None]*dy[None,:,None];dist=np.diff(zc)[None,None,:]
        e=(ff*area/dist)[ok]*1e-3
        ij.append(ids[sa][ok]);ji.append(ids[sb][ok]);gvals.append(e)
        if a==2:
            sel=np.zeros(ok.shape,bool);sel[:,:,izf-1]=core
            jet.append(sel[ok])
        else:jet.append(np.zeros(len(e),bool))
    ii,jj,g,jmask=map(np.concatenate,(ij,ji,gvals,jet))
    n=int(raw_mask.sum())
    conn=coo_matrix((np.ones(len(ii)),(ii,jj)),shape=(n,n)).tocsr()
    nc,labels=connected_components(conn,directed=False)
    # locate inlet and all lid faces prior to filtering fragments.
    pvec=[]
    for layer,area in [(izi-1,inlet_area),(nz-1,disk_area[0]),(nz-1,disk_area[1])]:
        volids=ids[:,:,layer];ok=(volids>=0)&(area>0)
        b=np.zeros(n);b[volids[ok]]=area[ok]*1e-6;pvec.append(b)
    rawB=np.stack(pvec,axis=1)
    inlet_comp=labels[np.argmax(rawB[:,0])]
    connected_area=rawB[labels==inlet_comp].sum(axis=0)
    print('  raw volume cc',float(np.sum(vfrac*dx[:,None,None]*dy[None,:,None]*dz[None,None,:])/1000),
          'components',nc,'inlet-connected port area mm2',connected_area*1e6,'floor mm2',floor_area,flush=True)
    if np.any(connected_area<=0) or (not fixed and floor_area<.1*nominal):
        return None,dict(status='disconnected or near-closed outlet; acoustics not evaluated',h_mm=h,sub=m,components=int(nc),floor_mm2=floor_area,port_mm2=(connected_area*1e6).tolist())
    keep=labels==inlet_comp;ren=np.full(n,-1,dtype=int);ren[keep]=np.arange(keep.sum())
    edges=keep[ii]&keep[jj];ii,jj,g,jmask=ren[ii[edges]],ren[jj[edges]],g[edges],jmask[edges]
    vraw=(vfrac*dx[:,None,None]*dy[None,:,None]*dz[None,None,:])[raw_mask]*1e-9
    v=vraw[keep];B=rawB[keep]/connected_area
    pos=np.c_[tuple(ax[ind] for ax,ind in zip([xc,yc,zc],np.where(raw_mask)))][keep]
    # Loss via local tube hydraulic radii; compare +/-50% and lossless.
    # For full teardrop profile 2A/P differs slightly from circle radius.
    pr=G.teardrop(1.,1.,512);per=float(np.linalg.norm(pr-np.roll(pr,1,axis=0),axis=1).sum());hyd=2*np.pi/per
    dm,im=cKDTree(G.MAIN).query(pos);db,ib=cKDTree(G.BLEED).query(pos)
    # nearest normalized tube distance, cavity overrides inside chamber.
    rm=G.MR[im];rb=G.BR
    r=np.where(dm/rm<=db/rb,rm,rb)*hyd
    cav=(pos[:,0]**2+pos[:,1]**2<21**2)&(pos[:,2]>=G.ZF)
    r[cav]=21.
    r*=1e-3
    K=lap(len(v),ii,jj,g)
    Ka=lap(len(v),ii,jj,g*.5*(1/r[ii]+1/r[jj]))
    Kj=lap(len(v),ii[jmask],jj[jmask],g[jmask])
    # Rjet on floor interface: use actual sampled area and layer-centre distance.
    jet_area=np.sum(g[jmask])*np.diff(zc)[izf-1]*1e-3
    jd=np.diff(zc)[izf-1]*1e-3
    em=RHO*np.array([dz[izi-1],dz[-1],dz[-1]])*.0005/connected_area
    info=dict(status='connected',h_mm=h,sub=m,offset_mm=offset,ndof=int(len(v)),components=int(nc),
              volume_cc=float(v.sum()*1e6),excluded_volume_cc=float(vraw[~keep].sum()*1e6),floor_mm2=floor_area,
              connected_jet_area_mm2=float(jet_area*1e6),port_mm2=(connected_area*1e6).tolist(),
              equivalent_hydraulic_radius_ratio=hyd)
    return (K,Ka,Kj,v,r,B,em,jet_area,jd),info

def reduce(geo,nm):
    K,Ka,Kj,v,r,B,em,sa,jd=geo;n=len(v)
    iv=1/np.sqrt(v);I=diags(iv);K0=(I@K@I).tocsc()
    b=iv[:,None]*B
    fac=splu(K0+eye(n,format='csc'))
    op=LinearOperator(K0.shape,matvec=fac.solve,dtype=float)
    val,U=eigsh(K0,k=nm,sigma=-1.,which='LM',OPinv=op,tol=1e-8)
    jj=np.argsort(val);val=val[jj];U=U[:,jj]
    rem=b-U@(U.T@b);R=fac.solve(rem);R-=U@(U.T@R)
    u,s,_=np.linalg.svd(R,full_matrices=False);U=np.c_[U,u[:,s>s.max()*1e-10]]
    q=iv[:,None]*U
    return dict(K=U.T@(K0@U),M=U.T@U,Ka=q.T@(Ka@q),Ma=q.T@((v/r)[:,None]*q),Kj=q.T@(Kj@q),B=q.T@B,em=em,sa=sa,jd=jd,
                eig_Hz=(C/2/np.pi*np.sqrt(np.maximum(val,0))).tolist(),modes=nm,residuals=U.shape[1]-nm)

def jet_factor(w,sa,jd,jetscale):
    if jetscale==0 or sa<=0:return 0j
    # same nominal-area linearized exit resistance as 1D; not CFD.
    Rj=jetscale*RHO*Q/(np.pi*(G.BR*1e-3)**2)**2
    return 1/(1+Rj*sa/(1j*w*RHO*jd))-1

def matrix(red,w,loss,jet):
    k2=(w/C)**2;dv=np.sqrt(2*ETA/(RHO*w));dt=dv/np.sqrt(PR)
    return red['K']-k2*red['M']+(1j-1)*loss*(dv*red['Ka']+k2*(GAMMA-1)*dt*red['Ma'])+jet_factor(w,red['sa'],red['jd'],jet)*red['Kj']

def full_matrix(geo,w,loss,jet):
    K,Ka,Kj,v,r,B,em,sa,jd=geo;k2=(w/C)**2;dv=np.sqrt(2*ETA/(RHO*w));dt=dv/np.sqrt(PR)
    return (K-diags(k2*v)+(1j-1)*loss*(dv*Ka+diags(k2*(GAMMA-1)*dt*v/r))+jet_factor(w,sa,jd,jet)*Kj).tocsc()

def ports(red,w,loss,jet):
    return 1j*w*RHO*(red['B'].T@np.linalg.solve(matrix(red,w,loss,jet),red['B']))+1j*w*np.diag(red['em'])

def load(w,foam=2e6,physical=False):
    # Seven parallel holes, each with total foam resistance scaled by 7.
    # 'physical' includes the 6 mm lid pocket and 4.5 mm remnant hole length.
    a=.00125;l=.0045 if physical else .0025
    t=A.mm(A.cyl(w,a,l+.6*a),A.series_R(foam*7))
    zh,uh=A.zin_and_uout(t,A.z_rad(w,a));z=zh/7;uro=7*uh*z
    if physical:
        znew,u=A.zin_and_uout(A.cyl(w,.01,.006),z)
        return znew,u*znew*uro
    return z,uro

def loaded(zz,zload,outidx):
    # two port submatrix; positive U into the domain.
    u=zz[0,outidx]/(zz[outidx,outidx]+zload)
    return zz[0,0]-zz[0,outidx]*u,u

def curve(red,f=F,loss=1.,jet=1.,outidx=1,foam=2e6,physical=False):
    w=2*np.pi*f;zl,uro=load(w,foam,physical)
    z=np.empty(len(f),complex);trans=np.empty(len(f),complex)
    for i,wi in enumerate(w):
        zz=ports(red,wi,loss,jet)
        z[i],trans[i]=loaded(zz,zl[i],outidx)
    zin,ud=A.zin_and_uout(A.mouthpiece(w),z)
    return zin,ud*trans*uro

def peak_data(f,z,u,zref,uref):
    j=find_peaks(abs(z),prominence=1e6)[0]
    k=find_peaks(abs(zref),prominence=1e6)[0]
    aim=np.array([k[np.argmin(abs(f[k]-t))] for t in 116.5*np.arange(2,9)])
    rows=[]
    for k,i in enumerate(aim):
        t=f[i];lb=t/np.sqrt(t/f[aim[k-1]]) if k else t*.80
        ub=np.sqrt(t*f[aim[k+1]]) if k<6 else t*1.06
        p=j[(f[j]>=lb)&(f[j]<ub)]
        if not len(p):
            rows.append(dict(target_Hz=float(t),f_Hz=None,ratio=0.,cents=None));continue
        q=p[np.argmin(abs(f[p]-t))]
        th=abs(z[q])/np.sqrt(2);l=q;r=q
        while l>0 and abs(z[l])>th:l-=1
        while r<len(z)-1 and abs(z[r])>th:r+=1
        width=None
        if l<q<r and abs(z[l])<=th and abs(z[r])<=th:
            fl=np.interp(th,abs(z[l:l+2]),f[l:l+2]);fr=np.interp(th,abs(z[r-1:r+1])[::-1],f[r-1:r+1][::-1]);width=f[q]/(fr-fl)
        rows.append(dict(target_Hz=float(t),f_Hz=float(f[q]),cents=float(1200*np.log2(f[q]/t)),ratio=float(abs(z[q])/abs(zref[i])),
                    Z_MPa_s_m3=float(abs(z[q])/1e6),Q=None if width is None else float(width),
                    transfer_dB=float(20*np.log10(abs(u[i]*z[i]/(uref[i]*zref[i]))))))
    return rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--grids',nargs='+',type=float,default=[2.,1.5,1.1]);ap.add_argument('--sub',type=int,default=3)
    ap.add_argument('--modes',type=int,default=32);ap.add_argument('--direct',action='store_true');ap.add_argument('--original',action='store_true');args=ap.parse_args()
    w=2*np.pi*F;T,z,_=A.trumpet(w);zr,ur=A.zin_and_uout(T,z)
    z1,u1=O.radiated(X,w)
    out=OUT/('c02_3d_original' if args.original else 'c02_3d_portfix')
    data=dict(status='3D reduced pressure FV, not measured',cad='c099109',fixed=not args.original,fluid=dict(rho=RHO,c=C,eta=ETA),oneD=peak_data(F,z1,u1,zr,ur),grids=[])
    curves={}
    for h in args.grids:
        st=time.monotonic();print('grid',h,flush=True)
        geo,info=geometry(h,args.sub,not args.original)
        if geo is None:
            data['grids'].append(info);out.with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n');continue
        print('  dof',info['ndof'],'jet area',info['connected_jet_area_mm2'],flush=True)
        red=reduce(geo,args.modes);info.update(eig_Hz=red['eig_Hz'],modes=red['modes'],residuals=red['residuals']);info['cases']={}
        for name,loss,jet,o,foam,physical in [('nominal',1.,1.,1,2e6,False),('no_jet',1.,0.,1,2e6,False),('low_loss',.5,1.,1,2e6,False),('high_loss',1.5,1.,1,2e6,False),('full_face',1.,1.,2,2e6,False),('lid_pocket',1.,1.,1,2e6,True)]:
            z,u=curve(red,F,loss,jet,o,foam,physical)
            rows=peak_data(F,z,u,zr,ur)
            info['cases'][name]=dict(peaks=rows,min_Re_Z=float(z.real.min()))
            print(' ',name,[(p['f_Hz'], None if p['f_Hz'] is None else round(p['ratio'],2),None if p['f_Hz'] is None else round(p['cents'],1)) for p in rows],flush=True)
            if name=='nominal':curves[h]=(z,u)
        if args.direct and h==args.grids[0]:
            checks=[]
            for f in [233.,466.,800.]:
                w0=2*np.pi*f;K,Ka,Kj,v,r,B,em,sa,jd=geo
                zfull=1j*w0*RHO*(B.T@splu(full_matrix(geo,w0,1.,1.)).solve(B.astype(complex)))+1j*w0*np.diag(em)
                zred=ports(red,w0,1.,1.)
                zl,_=load(np.array([w0]));a,_=loaded(zfull,zl[0],1);b,_=loaded(zred,zl[0],1)
                checks.append(dict(f_Hz=f,port_error=float(np.linalg.norm(zfull-zred)/np.linalg.norm(zfull)),loaded_error=float(abs(a-b)/abs(a))))
            info['direct']=checks;print('  direct',checks,flush=True)
        info['elapsed_s']=time.monotonic()-st;data['grids'].append(info);out.with_suffix('.json').write_text(json.dumps(data,indent=2)+'\n')
        del geo,red
    if not curves:return
    fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True,layout='constrained')
    for z,u,label in [(z1,u1,'C02 straight 1D')]+[(z,u,f'3D {h} mm') for h,(z,u) in curves.items()]:
        ax[0].plot(F,abs(z)/1e6,label=label)
        ax[1].plot(F,20*np.log10(abs(z*u/(zr*ur))),label=label)
    ax[0].set(yscale='log',ylabel='|Z| (MPa s/m³)',title='C02 CAD, repaired bleed outlet (calculated, not measured)' if not args.original else 'C02 original CAD')
    ax[1].set(xlabel='Frequency (Hz)',ylabel='Outlet transfer vs reference (dB)')
    for a in ax:a.grid(alpha=.2);a.legend()
    fig.savefig(out.with_suffix('.png'),dpi=150)
    h=min(curves);z,u=curves[h]
    np.savetxt(out.with_suffix('.csv'),np.c_[F,z.real,z.imag,u.real,u.imag],delimiter=',',header='Hz,Z_Re,Z_Im,Uout_per_Pin_Re,Uout_per_Pin_Im',comments='',fmt='%.10g')

if __name__=='__main__':main()
