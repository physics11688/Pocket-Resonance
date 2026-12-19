"""Retune F candidate and foam-free terminal to include detuned fundamental and
pedal region. Explicitly compare to the reference's *nonharmonic* low impedance,
not a desired extra resonance at 116.5 Hz. Computed 1D only.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
import f01_bell_compensation as F
A,E=F.A,F.E
TARGET=F.TARGET

def run(src,weight,nfev):
    old=json.loads(src.read_text());k=old['k'];p=np.array(old['main']);ss=np.array(old['branches']).reshape(k,3)
    t=F.T.copy()
    # Add explicit low-frequency constraints over 30-210 Hz, plus all normal modes.
    f=np.unique(np.r_[np.arange(30,231,4.),np.arange(234,1601,8.),np.arange(1610,3401,24.),TARGET,
                       80.25,116.5,np.arange(110.5,123.,3.),np.ravel(TARGET[:,None]+np.array([-20,-12,-5,5,12,20])[None,:])])
    m=E.Model(f,n=100); idx=np.searchsorted(f,TARGET)
    near=np.min(abs(f[:,None]-TARGET[None,:]),axis=1)<=20
    low=f<220; high=f>=1000; band=(f>=170)&(f<=1600)
    scale=np.maximum(1e6,abs(m.zt))
    lo=np.r_[np.full(F.NC,3.6),.95]
    hi=np.r_[np.full(F.NC,10.),1.20]
    if k:
        bounds=np.linspace(.10,.90,k+1)
        for a,b in zip(bounds[:-1],bounds[1:]):
            lo=np.r_[lo,a,3.,20.];hi=np.r_[hi,b-.005,16.,220.]
    # Terminal can now move; preserve unobstructed single outlet, no foam.
    lo=np.r_[lo,4.5,60,30,5,60];hi=np.r_[hi,9,260,130,12,250]
    x0=np.r_[p,ss.ravel(),t]
    def err(x):
        p,ss=F.unpack(x[:-5],k);t=x[-5:]
        z,g=F.evaluate(m,p,ss,n=80,term=t)
        rat=z[idx]/m.zt[idx]; d=E.db(g,m.gt)
        er=(z-scale)/(z+scale)-(m.zt-scale)/(m.zt+scale)
        # Compare complex tube loading in low band on same frequencies; special
        # importance for impedance trough around pedal and false strong peaks.
        lr=z[low]/m.zt[low]
        pd=F.dc(p,ss,junction_k=.3,term=t)
        return np.r_[4*np.log(abs(rat)),5*np.angle(rat),
                     1.3*er[near].real,1.3*er[near].imag,
                     weight*np.log(abs(lr)),weight*np.sin(np.angle(lr)),weight*(1-np.cos(np.angle(lr))),
                     .45*er[~high].real,.45*er[~high].imag,.3*er[high].real,.3*er[high].imag,
                     .18*np.maximum(d[idx]+30,0),.05*np.maximum(d[band]+15,0),
                     .13*np.diff(p[:-1],2),.055*max(pd-190,0),
                     .025*max(F.volumes(p,ss,term=t)['total_cc']-310,0)]
    fit=least_squares(err,np.clip(x0,lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=nfev,x_scale='jac',ftol=2e-6,xtol=2e-6)
    p,ss=F.unpack(fit.x[:-5],k);t=fit.x[-5:]
    m=E.Model(np.unique(np.r_[np.arange(30,3400.01,.25),TARGET]),n=140)
    z,g=F.evaluate(m,p,ss,n=240,term=t);zz,gg=F.evaluate(m,p,ss,n=480,term=t)
    report=F.profile_report(m,zz,gg)
    j=np.argmin(abs(m.f-116.5));peak=find_peaks(abs(zz))[0];low=peak[m.f[peak]<200]
    report['pedal_116p5_absZ_MPa_s_m3']=float(abs(zz[j])/1e6)
    report['pedal_116p5_phase_deg']=float(np.angle(zz[j],deg=True))
    report['peaks_under_200']=[[float(m.f[i]),float(abs(zz[i])/1e6)] for i in low]
    res=dict(name=f'F2-pedal-{weight}',k=k,seed=old['seed'],cost=float(2*fit.cost),nfev=fit.nfev,
             fit_status=int(fit.status),main=p.tolist(),branches=ss.tolist(),term=t.tolist(),
             main_length_mm=float(p[-1]*1000),dc_Pa=F.dc(p,ss,term=t),
             dc_junction_sensitivity_Pa=F.dc(p,ss,junction_k=.3,term=t),
             stress_dc_Pa=F.dc(p,ss,stress=True,junction_k=1,term=t),
             volume=F.volumes(p,ss,term=t),report=report,
             convergence_relative_Z_L2=float(np.linalg.norm(zz-z)/np.linalg.norm(zz)))
    print(res['name'],res['main_length_mm'],res['dc_Pa'],res['volume']['total_cc'],report['ratio_min'],report['ratio_max'],report['phase_max_deg'],report['reflection_low_rms'],report['pedal_116p5_absZ_MPa_s_m3'],report['pedal_116p5_phase_deg'],report['peaks_under_200'],flush=True)
    return res
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('source',type=Path);ap.add_argument('--weight',type=float,default=.5);ap.add_argument('--nfev',type=int,default=80);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    args.out.write_text(json.dumps(run(args.source,args.weight,args.nfev),indent=1,allow_nan=False)+'\n')
