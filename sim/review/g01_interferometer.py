"""G: passive through-flow split/recombine topology, no blind branches,
no long shared main, no muffler chamber. 1D screening only. HQ principle,
DOI 10.1121/1.2940580. Acoustic convection omitted, mean flow split and
incremental local losses included. Circular cross sections and point junctions.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares,brentq
from scipy.signal import find_peaks
import slotting_onset as S
E=S.B.E; A=E.A; O=E.O; TARGET=S.TARGETS
Q=.0002

def drop(d,l,q,k=1.,stress=False):
    if q<=0:return 0.
    d*=.001; l*=.001; v=q/(np.pi*d*d/4); re=A.RHO*v*d/A.ETA
    return ((2 if stress else 1)*O._darcy(re,.0001/d if stress else 0)*l/d+k*(1.5 if stress else 1))*A.RHO*v*v/2

def split(paths,q,stress=False):
    if len(paths)==1:return [q]
    if q==0:return [0.,0.]
    assert len(paths)==2
    fun=lambda u:drop(*paths[0],u,k=1.5,stress=stress)-drop(*paths[1],q-u,k=1.5,stress=stress)
    u=brentq(fun,0,q,xtol=1e-12);return [u,q-u]

def parallel(ts):
    # Inward velocities Y matrix from reciprocal two-port T. Sum at both
    # junctions (equal pressure & total volume velocity). Convert back to T.
    y11=sum(t[1,1]/t[0,1] for t in ts)
    y22=sum(t[0,0]/t[0,1] for t in ts)
    a12=sum(1/t[0,1] for t in ts)
    return np.array([[y22/a12,1/a12],[(y11*y22-a12*a12)/a12,y11/a12]])

def unpack(x,n,pathcount):
    return x[:2],x[2:-2].reshape(n,pathcount,2),x[-2:]

def network(m,x,n,pathcount,q=Q,stress=False):
    pre,stages,post=unpack(x,n,pathcount)
    w=m.w
    p=A.chain([A.mouthpiece(w),A.cone(w,.0044,pre[0]*.0005,.01,n=5),E.pipe(w,*pre,q,1.)])
    for paths in stages:
        rates=split(paths,q,stress)
        ts=[E.pipe(w,*path,u,1.5) for path,u in zip(paths,rates)]
        p=A.mm(p,parallel(ts) if pathcount>1 else ts[0])
    p=A.mm(p,E.pipe(w,*post,q,1.))
    z,u=A.zin_and_uout(p,A.z_rad(w,post[0]*.0005))
    return z,abs(z*u)

def dc(x,n,pathcount,q=Q,stress=False):
    pre,stages,post=unpack(x,n,pathcount)
    v=drop(*pre,q,1.,stress)+drop(*post,q,1.,stress)
    for paths in stages:
        rates=split(paths,q,stress)
        v+=drop(*paths[0],rates[0],1.5,stress)
    return float(v)

def vol(x):
    dl=x.reshape(-1,2)
    return float(np.sum(np.pi*(dl[:,0]/2)**2*dl[:,1])/1000)

def optimize(n,pathcount,seed,nfev):
    rng=np.random.default_rng(seed)
    f=np.unique(np.r_[np.arange(60,1601,9.),np.arange(1610,3401,28.),TARGET,np.ravel(TARGET[:,None]+np.array([-15,-7,7,15])[None,:]),116.5])
    m=E.Model(f);idx=np.searchsorted(f,TARGET);scale=np.maximum(1e6,abs(m.zt))
    near=np.min(abs(f[:,None]-TARGET[None,:]),axis=1)<=16
    band=(f>=170)&(f<=1600); low=f<220
    lo=np.r_[7,10,np.tile([5,40],n*pathcount),5,20]
    hi=np.r_[16,150,np.tile([20,950],n*pathcount),13,150]
    start=np.r_[10,60,np.ravel(np.c_[rng.uniform(8,14,n*pathcount),rng.uniform(200,850,n*pathcount)]),9,90]
    def error(x):
        z,g=network(m,x,n,pathcount)
        rat=z[idx]/m.zt[idx]; dd=E.db(g,m.gt)
        er=(z-scale)/(z+scale)-(m.zt-scale)/(m.zt+scale)
        return np.r_[4*np.log(abs(rat)),5*np.angle(rat),1.0*er[near].real,1.0*er[near].imag,
                     .6*er[low].real,.6*er[low].imag,.27*er.real,.27*er.imag,
                     .12*np.maximum(dd[idx]+25,0),.05*np.maximum(dd[band]+15,0),
                     .05*max(dc(x,n,pathcount)-200,0),.03*max(vol(x)-260,0)]
    fit=least_squares(error,start,bounds=(lo,hi),max_nfev=nfev,x_scale='jac',ftol=1e-6)
    x=fit.x
    f=np.unique(np.r_[np.arange(30,3400.01,.25),TARGET]);m=E.Model(f);z,g=network(m,x,n,pathcount)
    idx=np.searchsorted(f,TARGET);rat=z[idx]/m.zt[idx];dd=E.db(g,m.gt)
    assert np.all(np.isfinite(z)) and np.all(z.real>0)
    ip=np.searchsorted(f,116.5)
    pre,stages,post=unpack(x,n,pathcount)
    peaks=find_peaks(abs(z))[0]
    return dict(name=f'G{n}x{pathcount}-{seed}',stages=n,pathcount=pathcount,seed=seed,parameters=x.tolist(),
                pipe_pairs_mm='diameter,length: inlet; each stage paths; outlet',
                cost=float(2*fit.cost),nfev=fit.nfev,fit_status=int(fit.status),
                total_air_cc=vol(x),shortest_through_path_mm=float(pre[1]+np.min(stages[:,:,1],axis=1).sum()+post[1]),
                longest_through_path_mm=float(pre[1]+np.max(stages[:,:,1],axis=1).sum()+post[1]),
                nominal_path_flow_Lps=[[float(u*1e3) for u in split(paths,Q)] for paths in stages],
                dc_Pa={str(q):dc(x,n,pathcount,q*1e-3) for q in (.05,.1,.2,.3,.5)},
                stress_dc_Pa=dc(x,n,pathcount,stress=True),
                same_f_ratio=abs(rat).tolist(),phase_deg=np.angle(rat,deg=True).tolist(),
                target_outlet_transfer_dB=dd[idx].tolist(),band_worst_dB=float(dd[(f>=170)&(f<=1600)].max()),
                pedal_absZ_MPa_s_m3=float(abs(z[ip])/1e6),pedal_phase_deg=float(np.angle(z[ip],deg=True)),
                peaks_60_200=[[float(f[j]),float(abs(z[j])/1e6)] for j in peaks if 60<f[j]<200])

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--stages',type=int,default=2);a.add_argument('--paths',type=int,default=2);a.add_argument('--seed',type=int,default=42);a.add_argument('--nfev',type=int,default=100);a.add_argument('--out',type=Path,required=True);args=a.parse_args()
    assert args.paths in (1,2)
    result=optimize(args.stages,args.paths,args.seed,args.nfev)
    args.out.write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    print(result,flush=True)
