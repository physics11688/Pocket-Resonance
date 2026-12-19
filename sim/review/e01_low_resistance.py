"""E-series low-DC reactive muffler candidate exploration, 1D only.
Compare at common input volume velocity; never infer actual SPL or safety.
E1 = three through expansion chambers. E2 = two through expansion chambers
plus two damped blind side branches (no mean through-flow in side branches).
"""
from pathlib import Path
import sys,json,argparse,time,multiprocessing as mp
import numpy as np
from scipy.optimize import differential_evolution
from scipy.signal import find_peaks
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'sim'))
import acoustics as A
import opt_v02_bore as O
from resistance_check import trumpet as dc_trumpet
X=np.array(json.loads((ROOT/'sim/results/v02_bore.json').read_text())['x'])
TARGET=116.5*np.arange(2,9)
FLOW=.0002
# geometry: [bleed d,L, chamber1 cc/R, link1 d,L, chamber2 cc/R,
#            link2 d,L, chamber3 cc/R, exit d,L, foam/1e6] for E1.
# E2 uses first 8 entries, then blind branches [neck d,L, V, R/1e6] *2,
# exit d,L, foam/1e6. 7 parallel exit holes fixed.
B1=[(6,12),(80,270),(12,65),(12,22),(6,13),(10,110),(12,65),(12,22),
    (6,13),(10,110),(12,65),(12,22),(2.5,4.5),(3,14),(0,.35)]
B2=B1[:8]+[(2.5,7),(3,45),(5,35),(.03,1.5)]*2+B1[-3:]
def shunt(y):
    z=np.zeros((2,2,len(y)),complex);z[0,0]=z[1,1]=1;z[1,0]=y;return z
def pipe(w,d,l,flow,k=1.,corr=1.):
    a=d*.0005
    # K q rho /S² is the incremental (small perturbation) resistance.
    return A.mm(A.cyl(w,a,(l+.6*a*1000*corr)*.001),A.series_R(k*A.RHO*flow/(np.pi*a*a)**2))
def chamber(w,v,r):
    a=r*.001;return A.cyl(w,a,v*1e-6/(np.pi*a*a))
def side(w,d,l,v,r,corr=1.,damping=1.,radius=None):
    # distributed neck + compliance-only sealed cavity; approximate end
    # corrections, acoustic liner resistance. No steady branch throughflow.
    t=A.mm(A.cyl(w,d*.0005,(l+.6*d*corr)*.001),A.series_R(r*1e6*damping))
    zc=A.RHO*A.C*A.C/(1j*w*v*1e-6)
    if radius is not None:
        cav=chamber(w,v,radius)
        zc=cav[0,0]/cav[1,0]  # closed cylindrical cavity, U_end=0
    z,_=A.zin_and_uout(t,zc)
    return shunt(1/z)
def outlet(w,d,l,foam,flow,corr=1.):
    a=d*.0005
    t=A.mm(A.cyl(w,a,(l+.6*a*1000*corr)*.001),
           A.series_R(foam*7e6 + A.RHO*(flow/7)/(np.pi*a*a)**2))
    z,u=A.zin_and_uout(t,A.z_rad(w,a))
    return z/7,7*u*z/7
def volume(x,kind):
    tubes=lambda d,l:np.pi*(d*.5)**2*l/1000
    v=x[2]+x[6]+tubes(x[0],x[1])+tubes(x[4],x[5])
    if kind=='E1':v+=x[10]+tubes(x[8],x[9])
    else:
        for i in [8,12]:v+=x[i+2]+tubes(x[i],x[i+1])
    return v+7*tubes(x[-3],x[-2])
def dc(x,kind,q=FLOW,stress=False):
    if q==0:return 0.
    # Smooth equivalent-circle DC; local losses K=2 at each expansion /
    # contraction leg, 1 at outlet, roughness+curved-factor scenario.
    rs,dl=O.profile(X)
    rough=.0001 if stress else 0; mult=2 if stress else 1
    def drop(d,l,k):
        s=np.pi*(d*.0005)**2;v=q/s;re=A.RHO*v*d*.001/A.ETA
        return (mult*O._darcy(re,rough/(d*.001))*l/d+k*(1.5 if stress else 1))*A.RHO*v*v/2
    v=q/(np.pi*rs**2); re=A.RHO*v*2*rs/A.ETA
    p=float(np.sum(mult*O._darcy(re,rough/(2*rs))*dl/(2*rs)*A.RHO*v*v/2))
    p+=drop(x[0],x[1],2)+drop(x[4],x[5],2)
    if kind=='E1':p+=drop(x[8],x[9],2)
    # each exit hole takes q/7
    p+=O.pipe_drop(q/7,x[-3]*.001,x[-2]*.001,1)
    p+=x[-1]*1e6*q
    return float(p)
class Model:
    def __init__(self,f,n=100):
        self.f=np.asarray(f);self.w=2*np.pi*self.f
        r=np.interp((np.arange(n)+.5)/n,np.linspace(0,1,6),X[:6])*1e-3
        self.main=A.chain([A.mouthpiece(self.w),A.cone(self.w,.0044,r[0],.01,n=5)]+[A.cyl(self.w,a,X[6]/n) for a in r])
        t,zo,_=A.trumpet(self.w)
        self.zt,ut=A.zin_and_uout(t,zo);self.gt=abs(self.zt*ut)
        # baseline C02 existing 1D, use same main resolution and original
        # assumed tube / lid / foam parameters; O.muffler_end DC jet only.
        a=X[-2]*.0005
        tb=A.chain([self.main,A.cyl(self.w,a,X[-1]*.001+.6*a),A.series_R(A.RHO*FLOW/(np.pi*a*a)**2),A.cyl(self.w,.021,.072)])
        h=A.mm(A.cyl(self.w,.00125,.0025+.6*.00125),A.series_R(2e6*7))
        zh,uh=A.zin_and_uout(h,A.z_rad(self.w,.00125))
        self.zb,ub=A.zin_and_uout(tb,zh/7); self.gb=abs(ub*self.zb*zh*uh)
    def eval(self,x,kind,flow=FLOW,corr=1.,damping=1.,main=None,side_radius_mm=None):
        w=self.w
        seq=[self.main if main is None else main,pipe(w,x[0],x[1],flow,2,corr),chamber(w,x[2],x[3])]
        if kind=='E2':seq.append(side(w,*x[8:12],corr,damping,side_radius_mm))
        seq += [pipe(w,x[4],x[5],flow,2,corr),chamber(w,x[6],x[7])]
        if kind=='E1':seq += [pipe(w,x[8],x[9],flow,2,corr),chamber(w,x[10],x[11])]
        else:seq.append(side(w,*x[12:16],corr,damping,side_radius_mm))
        load,h=outlet(w,*x[-3:],flow,corr)
        z,u=A.zin_and_uout(A.chain(seq),load)
        return z,abs(u*z*h)
def db(a,b):
    return 20*np.log10(np.maximum(a,1e-20)/np.maximum(b,1e-20))
class Objective:
    def __init__(self,kind,cap=209,volcap=125,weight=1.):
        self.kind=kind;self.cap=cap;self.volcap=volcap;self.weight=weight
        f=np.arange(170,1601.,5)
        # find true trumpet peaks in dense grid once.
        m=Model(np.arange(180.,970.,.5),n=100)
        p=find_peaks(abs(m.zt))[0];t=np.array([m.f[p[np.argmin(abs(m.f[p]-q))]] for q in TARGET])
        self.f=np.unique(np.r_[f,t,np.ravel(t[:,None]+np.array([-10.,-5.,5.,10.])[None,:])]);self.m=Model(self.f,n=100)
        self.pi=np.searchsorted(self.f,t);self.t=t
        self.goal=np.minimum(-25,db(self.m.gb[self.pi],self.m.gt[self.pi])+3.)
        self.kref=np.interp(self.f,t,abs(self.m.zt[self.pi]))
    def __call__(self,x):
        m=self.m;z,g=m.eval(x,self.kind)
        p=self.pi;zu=z[p]/m.zt[p]
        amp=np.abs(zu);phase=np.angle(zu,deg=True)
        band=db(g,m.gt); rel=db(g,m.gb)
        pd=dc(x,self.kind);pv=volume(x,self.kind)
        # objective: meet DC + same-frequency pressure/phase targets,
        # prefer comparable peak attenuation while capping leaks across band.
        # Compare near-resonant pressure by complex reflection coefficient.
        er=(z-self.kref)/(z+self.kref)-(m.zt-self.kref)/(m.zt+self.kref)
        v=float(600*np.mean(abs(er)**2)+150*np.mean(np.maximum(abs(np.log(amp))-.12,0)**2)+.03*np.mean(phase**2)+
                  .2*np.mean(np.maximum(abs(phase)-20,0)**2)+2*np.mean(np.maximum(band[p]-self.goal,0)**2)+
                  .5*np.mean(np.maximum(band+18,0)**2)+.35*np.max(np.maximum(band+12,0))**2+
                  .1*np.mean(np.maximum(rel-6,0)**2)+.02*pd+
                  .10*max(pd-self.cap,0)**2+.10*max(pv-self.volcap,0)**2+.025*pv)
        return v
def report(m,x,kind,flow=FLOW,corr=1.,damping=1.,main=None,side_radius_mm=None):
    z,g=m.eval(x,kind,flow,corr,damping,main,side_radius_mm);f=m.f
    peaks=find_peaks(abs(m.zt))[0];p=[peaks[np.argmin(abs(f[peaks]-t))] for t in TARGET]
    dpeaks=find_peaks(abs(z))[0]
    rr=[]
    for i in p:
        j=dpeaks[np.argmin(abs(f[dpeaks]-f[i]))]
        ratio=z[i]/m.zt[i]
        rr.append(dict(ref_Hz=float(f[i]),peak_Hz=float(f[j]),cents=float(1200*np.log2(f[j]/f[i])),
            peak_ratio=float(abs(z[j])/abs(m.zt[i])),same_f_ratio=float(abs(ratio)),phase_deg=float(np.angle(ratio,deg=True)),
            real_ratio=float(z[i].real/m.zt[i].real),transfer_dB=float(db(g[i],m.gt[i])),
            baseline_transfer_dB=float(db(m.gb[i],m.gt[i]))))
    band=(f>=170)&(f<=1600)
    return dict(rows=rr,band_worst_dB=float(db(g,m.gt)[band].max()),band_median_dB=float(np.median(db(g,m.gt)[band])),
                baseline_band_worst_dB=float(db(m.gb,m.gt)[band].max()),
                max_dB_vs_C02=float(db(g,m.gb)[band].max()),median_dB_vs_C02=float(np.median(db(g,m.gb)[band])))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--iterations',type=int,default=80);ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--kinds',nargs='+',default=['E1','E2']);ap.add_argument('--out',default='e01_low_resistance_results.json');args=ap.parse_args()
    dense=Model(np.arange(100.,2000.01,.5),n=140);results=[]
    for kind in args.kinds:
        bounds=B1 if kind=='E1' else B2
        obj=Objective(kind)
        for seed in (61,137):
            with mp.get_context('fork').Pool(args.workers) as pool:
                res=differential_evolution(obj,bounds,seed=seed,maxiter=args.iterations,popsize=9,workers=pool.map,updating='deferred',polish=True,tol=1e-5)
            x=res.x
            r=dict(kind=kind,x=x.tolist(),seed=seed,cost=float(res.fun),dc_Pa=dc(x,kind),stress_dc_Pa=dc(x,kind,stress=True),
                   termination_air_cc=volume(x,kind),report=report(dense,x,kind))
            results.append(r); print(kind,seed,'cost',res.fun,'DC',r['dc_Pa'],'stress',r['stress_dc_Pa'],'volume',r['termination_air_cc'], 'worst',r['report']['band_worst_dB'], 'at goals',[(round(a['same_f_ratio'],2),round(a['phase_deg'],1),round(a['transfer_dB'],1)) for a in r['report']['rows']],flush=True)
            (HERE/args.out).write_text(json.dumps(dict(status='1D model estimates only',results=results),indent=2)+'\n')
    best=min(results,key=lambda r:r['cost']);x=best['x'];kind=best['kind']
    best['sensitivity']={str((q,c,d)):report(dense,x,kind,q,c,d) for q,c,d in [(.00005,1.,1.),(.0004,1.,1.),(.0002,.5,1.),(.0002,1.5,1.),(.0002,1.,.5),(.0002,1.,1.5)]}
    (HERE/args.out).write_text(json.dumps(dict(status='1D model estimates only',results=results,best=best),indent=2)+'\n')
if __name__=='__main__':main()
