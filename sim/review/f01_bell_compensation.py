"""F-series: replace some long-path/bell reactance by sealed distributed side tubes.
Independent 1D screen, no foam or ad hoc side-branch resistance. C04 termination
is retained. Same shortened main-length cap for no-branch control and candidates.
All dimensions/curves here are design estimates; not printed/played or 3D.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
import slotting_onset as S
import opt_c04_feel as C04
B=S.B; A=S.A; E=B.E
HERE=Path(__file__).resolve().parent
REF=json.loads((HERE.parent/'results/c04_feel.json').read_text())
P0=np.array(REF['main'])
T=np.array([REF['termination'][k] for k in ('bleed_d_mm','bleed_L_mm','chamber_cc','outlet_d_mm','outlet_L_mm')])
TARGET=S.TARGETS
CAP=1.20
NC=12

def unpack(x,k):
    p=x[:NC+1]
    sides=x[NC+1:].reshape(k,3)  # position fraction, diameter mm, length mm
    return p, sides[np.argsort(sides[:,0])]

def evaluate(m,p,sides,n=80,flow=E.FLOW,corr=1.,term=T):
    w=m.w
    # Branch mouths split the tube at the exact physical fractional location;
    # piecewise radius profile is sampled at midpoints within each span.
    # A fixed cell count per span prevents optimisation discontinuities.
    z=A.chain([A.mouthpiece(w),A.cone(w,.0044,p[0]*.001,.01,n=5)])
    ends=np.r_[0,sides[:,0],1]
    ns=max(4,int(np.ceil(n/(len(sides)+1))))
    for i,(a,b) in enumerate(zip(ends[:-1],ends[1:])):
        rs=np.interp(a+(np.arange(ns)+.5)*(b-a)/ns,np.linspace(0,1,len(p)-1),p[:-1])*.001
        z=A.mm(z,A.chain([A.cyl(w,r,p[-1]*(b-a)/ns) for r in rs]))
        if i<len(sides):
            _,d,l=sides[i]; rad=d*.0005
            branch=A.cyl(w,rad,l*.001+.6*rad*corr)
            # Closed distal end, zero volume velocity. Only geometric viscothermal loss.
            y=branch[1,0]/branch[0,0]
            z=A.mm(z,E.shunt(y))
    bd,bl,V,od,ol=term; a=od*.0005
    terminal=A.chain([E.pipe(w,bd,bl,flow,2,corr),E.chamber(w,V,21.),A.cyl(w,a,(ol+.6*od*.5*corr)*.001),A.series_R(1.5*A.RHO*flow/(np.pi*a*a)**2)])
    zi,u=A.zin_and_uout(A.mm(z,terminal),A.z_rad(w,a))
    return zi,abs(u*zi)

def dc(p,sides,q=.0002,stress=False,junction_k=.0,term=T):
    if not q:return 0.
    base=C04.dc(p,term,q,stress)
    for pos,d,l in sides:
        r=np.interp(pos,np.linspace(0,1,len(p)-1),p[:-1])*.001
        base+=junction_k*.5*A.RHO*(q/(np.pi*r*r))**2
    return float(base)

def volumes(p,sides,term=T):
    tubes=lambda d,l: np.pi*(d/2)**2*l/1000
    branch_cc=float(sum(tubes(d,l) for _,d,l in sides))
    main=float(B.vol(p))
    term=float(term[2]+tubes(term[0],term[1])+tubes(term[3],term[4]))
    return dict(main_cc=main,side_cc=branch_cc,termination_cc=term,total_cc=main+branch_cc+term,
                branch_length_mm=float(sides[:,2].sum()))

def profile_report(m,z,g):
    f=m.f; i=np.searchsorted(f,TARGET)
    rat=z[i]/m.zt[i]; dd=E.db(g,m.gt); band=(f>=170)&(f<=1600)
    scale=np.maximum(1e6,abs(m.zt)); er=(z-scale)/(z+scale)-(m.zt-scale)/(m.zt+scale)
    low=(f>=60)&(f<=230); hp=(f>=1000)&(f<=3400)
    peaks=find_peaks(abs(z))[0]; realpeaks=find_peaks(abs(m.zt))[0]
    rpk=[]
    for j in peaks:
        if 60<=f[j]<=1100 and abs(z[j])>10e6:
            rpk.append([float(f[j]),float(abs(z[j])/1e6)])
    return dict(ratio_min=float(abs(rat).min()),ratio_max=float(abs(rat).max()),phase_max_deg=float(abs(np.angle(rat,deg=True)).max()),
                same_f_ratio=abs(rat).tolist(),phase_deg=np.angle(rat,deg=True).tolist(),
                target_transfer_dB=dd[i].tolist(),band_worst_dB=float(dd[band].max()),
                high_worst_dB=float(dd[hp].max()),reflection_low_rms=float(np.sqrt(np.mean(abs(er[low])**2))),
                reflection_60_3400_rms=float(np.sqrt(np.mean(abs(er)**2))),
                peaks_over_10MPa_s_m3_60_1100=rpk)

def optimize(k,seed,max_nfev):
    rng=np.random.default_rng(seed)
    f=np.unique(np.r_[np.arange(60,1601,8.),np.arange(1610,3401,24.),TARGET,
                       np.ravel(TARGET[:,None]+np.array([-20,-12,-5,5,12,20])[None,:])])
    m=E.Model(f,n=100); idx=np.searchsorted(f,TARGET)
    near=np.min(abs(f[:,None]-TARGET[None,:]),axis=1)<=20
    low=f<=230; high=f>=1000; band=(f>=170)&(f<=1600)
    scale=np.maximum(1e6,abs(m.zt))
    start=np.r_[np.interp(np.linspace(0,1,NC),np.linspace(0,1,len(P0)-1),P0[:-1]),CAP-.015]
    # Branch mouth intervals are disjoint and fixed per branch (avoids ordering collisions).
    lo=np.r_[np.full(NC,3.6),.95]; hi=np.r_[np.full(NC,10.),CAP]
    if k:
        bounds=np.linspace(.10,.90,k+1)
        for a,b in zip(bounds[:-1],bounds[1:]):
            start=np.r_[start,rng.uniform(a+.01,b-.01),rng.uniform(6.,13.),rng.uniform(50.,180.)]
            lo=np.r_[lo,a,3.,20.]; hi=np.r_[hi,b-.005,16.,220.]
    def error(x):
        p,ss=unpack(x,k); z,g=evaluate(m,p,ss,n=72)
        rat=z[idx]/m.zt[idx]; d=E.db(g,m.gt)
        er=(z-scale)/(z+scale)-(m.zt-scale)/(m.zt+scale)
        pd=dc(p,ss,q=.0002,junction_k=.3)
        return np.r_[4*np.log(abs(rat)),5*np.angle(rat),
                     1.4*er[near].real,1.4*er[near].imag,
                     1.1*er[low].real,1.1*er[low].imag,
                     .4*er[~high].real,.4*er[~high].imag,.3*er[high].real,.3*er[high].imag,
                     .18*np.maximum(d[idx]+30,0),.05*np.maximum(d[band]+17,0),
                     .13*np.diff(p[:-1],2),.045*max(pd-190,0),
                     .015*max(volumes(p,ss)['total_cc']-310,0)]
    fit=least_squares(error,np.clip(start,lo+1e-7,hi-1e-7),bounds=(lo,hi),
                       max_nfev=max_nfev,x_scale='jac',ftol=2e-6,xtol=2e-6)
    p,ss=unpack(fit.x,k)
    # Optimization resolution is reported; validation uses 240 / 480 segments independently.
    dense=E.Model(np.unique(np.r_[np.arange(60,3400.01,.5),TARGET]),n=140)
    zi,g=evaluate(dense,p,ss,n=240); z2,g2=evaluate(dense,p,ss,n=480)
    rr=profile_report(dense,z2,g2)
    r=dict(name=f'F{k}-{seed}',k=k,seed=seed,cost=float(2*fit.cost),nfev=fit.nfev,
           fit_status=int(fit.status),main=p.tolist(),branches=ss.tolist(),main_length_mm=float(p[-1]*1000),
           dc_Pa=dc(p,ss),dc_junction_sensitivity_Pa=dc(p,ss,junction_k=.3),
           stress_dc_Pa=dc(p,ss,stress=True,junction_k=1),volume=volumes(p,ss),report=rr,
           convergence_relative_Z_L2=float(np.linalg.norm(z2-zi)/np.linalg.norm(z2)))
    print(r['name'],'len',r['main_length_mm'],'DC',r['dc_Pa'],'volume',r['volume']['total_cc'],'cost',r['cost'],'report',r['report']['ratio_min'],r['report']['ratio_max'],r['report']['phase_max_deg'],r['report']['reflection_low_rms'],flush=True)
    return r

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--k',type=int,required=True);ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--nfev',type=int,default=75);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.write_text(json.dumps(optimize(args.k,args.seed,args.nfev),indent=1,allow_nan=False)+'\n')
