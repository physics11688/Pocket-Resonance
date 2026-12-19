"""E2R high-order input-impedance fit, continuation of nominal 1D screening.
No measured trumpet or 3D geometry. Physical validation remains mandatory.
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
import e01_low_resistance as E
import e02_retune as R
HERE=E.HERE
D=json.loads((HERE/'e03_robust_results.json').read_text())
X=D['termination']
N=16
P0=np.r_[np.interp(np.linspace(0,1,N),np.linspace(0,1,len(D['main'])-1),D['main'][:-1]),D['main'][-1]]
def matrix(m,p,n=160):
    a=np.interp((np.arange(n)+.5)/n,np.linspace(0,1,len(p)-1),p[:-1])*.001
    return E.A.chain([E.A.mouthpiece(m.w),E.A.cone(m.w,.0044,a[0],.01,n=5)]+[E.A.cyl(m.w,r,p[-1]/n) for r in a])
def friction(p,q,rough=0.,factor=1.):
    if not q:return 0.
    a=np.interp((np.arange(240)+.5)/240,np.linspace(0,1,len(p)-1),p[:-1])*.001
    v=q/(np.pi*a*a);re=E.A.RHO*v*2*a/E.A.ETA
    return float(np.sum(E.O._darcy(re,rough/(2*a))*p[-1]/240/(2*a)*E.A.RHO*v*v/2)*factor)
def dc(p,q=.0002,stress=False):
    if not q:return 0.
    return E.dc(X,'E2',q,stress)-friction(R.BASE,q,.0001 if stress else 0.,2 if stress else 1.)+friction(p,q,.0001 if stress else 0.,2 if stress else 1.)
def vol(p):
    a=np.interp((np.arange(1000)+.5)/1000,np.linspace(0,1,len(p)-1),p[:-1])*.001
    return float(np.mean(np.pi*a*a)*p[-1]*1e6)
if __name__=='__main__':
    dense=E.Model(np.arange(100.,3700.01,.5),n=140)
    pi=find_peaks(abs(dense.zt))[0];peaks=np.array([dense.f[pi[np.argmin(abs(dense.f[pi]-t))]] for t in E.TARGET])
    f=np.unique(np.r_[np.arange(170,3401,6.),peaks,np.ravel(peaks[:,None]+np.array([-10,-5.,5.,10.])[None,:])])
    m=E.Model(f,n=140);idx=np.searchsorted(f,peaks)
    near=np.min(abs(f[:,None]-peaks),axis=1)<=10
    band=(f<=1600);high=(f>1000);low=~high
    # Use characteristic throat impedance scale (common unit) plus
    # frequency-dependent positive-real scale to avoid overfitting antipeaks.
    scale=np.maximum(1e6,abs(m.zt))
    goal=np.minimum(-25,E.db(m.gb[idx],m.gt[idx])+5.)
    def error(p,w):
        mt=matrix(m,p,n=110);z,g=m.eval(X,'E2',main=mt,side_radius_mm=16.)
        ratio=z[idx]/m.zt[idx];d=E.db(g,m.gt)
        er=(z-scale)/(z+scale)-(m.zt-scale)/(m.zt+scale)
        return np.r_[4*np.log(abs(ratio)),5*np.angle(ratio),.9*er[near].real,.9*er[near].imag,
                     w*er[high].real,w*er[high].imag,.36*er[low].real,.36*er[low].imag,
                     .14*np.maximum(d[idx]-goal,0),.05*np.maximum(d[band]+17,0),.25*max(0,d[band].max()+16),
                     .16*np.diff(p[:-1],2),.02*(p[:-1]-P0[:-1]),.07*max(dc(p)-160,0)]
    lo=np.r_[np.full(N,3.6),1.30];hi=np.r_[np.full(N,10.),1.46]
    out=[]
    for weight in (.4,1.0):
        fit=least_squares(lambda p:error(p,weight),np.clip(P0,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=80,x_scale='jac',ftol=2e-6,xtol=2e-6)
        p=fit.x;mt=matrix(dense,p);rep=E.report(dense,X,'E2',main=mt,side_radius_mm=16.)
        z,g=dense.eval(X,'E2',main=mt,side_radius_mm=16.);zt=dense.zt
        er=(z-np.maximum(1e6,abs(zt)))/(z+np.maximum(1e6,abs(zt)))-(zt-np.maximum(1e6,abs(zt)))/(zt+np.maximum(1e6,abs(zt)))
        denseband=(dense.f>=1000)&(dense.f<=3400)
        out.append(dict(weight=weight,main=p.tolist(),dc_Pa=dc(p),stress_dc_Pa=dc(p,stress=True),main_cc=vol(p),termination_cc=E.volume(X,'E2'),report=rep,highband_reflection_rms=float(np.sqrt(np.mean(abs(er[denseband])**2)))))
        print('weight',weight,'DC',dc(p),'RMS',out[-1]['highband_reflection_rms'],'phase',max(abs(r['phase_deg']) for r in rep['rows']),'min/max',min(r['same_f_ratio'] for r in rep['rows']),max(r['same_f_ratio'] for r in rep['rows']),'worst',rep['band_worst_dB'],flush=True)
        (HERE/'e05_broadband_results.json').write_text(json.dumps(dict(status='1D only',termination=X,results=out),indent=2)+'\n')
