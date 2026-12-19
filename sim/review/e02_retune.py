"""E-series main bore retuning with selected passive muffler. 1D screening only."""
from pathlib import Path
import json,argparse,sys
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
import e01_low_resistance as E
A=E.A;O=E.O;HERE=E.HERE
N=10
BASE=np.r_[np.interp(np.linspace(0,1,N),np.linspace(0,1,6),E.X[:6]),E.X[6]]
def main_matrix(m,p,n=140):
    a=np.interp((np.arange(n)+.5)/n,np.linspace(0,1,N),p[:N])*.001
    w=m.w;d=p[-1]/n
    return A.chain([A.mouthpiece(w),A.cone(w,.0044,a[0],.01,n=5)]+[A.cyl(w,r,d) for r in a])
def main_friction(p,q,rough=0.,factor=1.):
    if q==0:return 0.
    a=np.interp((np.arange(200)+.5)/200,np.linspace(0,1,N),p[:N])*.001
    v=q/(np.pi*a*a);re=A.RHO*v*2*a/A.ETA
    return float(np.sum(O._darcy(re,rough/(2*a))*p[-1]/200/(2*a)*A.RHO*v*v/2)*factor)
def full_dc(p,x,kind,q=.0002,stress=False):
    if q==0:return 0.
    return E.dc(x,kind,q,stress)-main_friction(BASE,q,.0001 if stress else 0,2 if stress else 1)+main_friction(p,q,.0001 if stress else 0,2 if stress else 1)
def mainvol(p):
    a=np.interp((np.arange(1000)+.5)/1000,np.linspace(0,1,N),p[:N])*.001
    return float(np.mean(np.pi*a*a)*p[-1]*1e6)
def run(candidate):
    kind=candidate['kind'];x=np.array(candidate['x'])
    dense=E.Model(np.arange(100.,2000.01,.5),n=140)
    j=find_peaks(abs(dense.zt))[0];peaks=np.array([dense.f[j[np.argmin(abs(dense.f[j]-t))]] for t in E.TARGET])
    grid=np.unique(np.r_[np.arange(170,1601,5.),peaks,np.ravel(peaks[:,None]+np.array([-10,-5,-2.5,2.5,5,10])[None,:])])
    m=E.Model(grid,n=140);ii=np.searchsorted(grid,peaks)
    near=np.min(abs(grid[:,None]-peaks[None,:]),axis=1)<=10
    kref=np.interp(grid,peaks,abs(m.zt[ii]))
    target=np.minimum(-25,E.db(m.gb[ii],m.gt[ii])+3.)
    def fun(p):
        z,g=m.eval(x,kind,main=main_matrix(m,p,n=100));r=z[ii]/m.zt[ii]
        db=E.db(g,m.gt);er=(z-kref)/(z+kref)-(m.zt-kref)/(m.zt+kref)
        return np.r_[3*np.log(abs(r)),4*np.angle(r),3*np.maximum(abs(np.log(abs(r)))-np.log(1.2),0),
                    4*np.maximum(abs(np.angle(r))-.349,0),1.5*er[near].real,1.5*er[near].imag,
                    .10*np.maximum(db[ii]-target,0),.015*np.maximum(db+17,0),.08*max(0,db.max()+15),
                    .10*np.diff(p[:N],2),.01*(p[:N]-BASE[:N]),.02*max(0,full_dc(p,x,kind)-209)]
    lo=np.r_[np.full(N,3.6),1.30];hi=np.r_[np.full(N,10.),1.46]
    res=least_squares(fun,BASE,bounds=(lo,hi),max_nfev=120,ftol=1e-7,xtol=1e-7,x_scale='jac')
    p=res.x
    report=E.report(dense,x,kind,main=main_matrix(dense,p))
    out=dict(kind=kind,termination=x.tolist(),main=p.tolist(),cost=float(2*res.cost),dc_Pa=full_dc(p,x,kind),stress_dc_Pa=full_dc(p,x,kind,stress=True),main_cc=mainvol(p),termination_cc=E.volume(x,kind),report=report,flow_curve=[dict(flow_Lps=q*1000,dc_Pa=full_dc(p,x,kind,q),stress_dc_Pa=full_dc(p,x,kind,q,True)) for q in (.00005,.0001,.0002,.0003,.0005)])
    out['sensitivity']={str((q,c,d)):E.report(dense,x,kind,q,c,d,main=main_matrix(dense,p)) for q,c,d in [(5e-5,1,1),(4e-4,1,1),(2e-4,.5,1),(2e-4,1.5,1),(2e-4,1,.5),(2e-4,1,1.5)]}
    print(kind,'cost',out['cost'],'DC',out['dc_Pa'],'stress',out['stress_dc_Pa'],'volume',out['main_cc']+out['termination_cc'],'worst',report['band_worst_dB'],'rows',[(round(a['same_f_ratio'],2),round(a['phase_deg'],1),round(a['transfer_dB'],1)) for a in report['rows']],flush=True)
    return out
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--source',default='e01_low_resistance_results.json');ap.add_argument('--out',default='e02_retune_results.json');args=ap.parse_args()
    rows=json.loads((HERE/args.source).read_text())['results'];out=[]
    for kind in sorted(set(a['kind'] for a in rows)):
        c=min((r for r in rows if r['kind']==kind),key=lambda r:r['cost'])
        out.append(run(c))
        (HERE/args.out).write_text(json.dumps(dict(status='1D estimates only',results=out),indent=2)+'\n')
