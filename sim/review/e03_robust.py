"""Joint retune of E2 with multiple mean-flow points. 1D screening only."""
import json
import numpy as np
from scipy.optimize import least_squares
import e01_low_resistance as E
import e02_retune as R
from scipy.signal import find_peaks
HERE=E.HERE
start=next(a for a in json.loads((HERE/'e02_retune_results.json').read_text())['results'] if a['kind']=='E2')
dense=E.Model(np.arange(100.,2000.01,.5),n=140)
j=find_peaks(abs(dense.zt))[0];peaks=np.array([dense.f[j[np.argmin(abs(dense.f[j]-t))]] for t in E.TARGET])
grid=np.unique(np.r_[np.arange(170,1601.,3.),peaks,np.ravel(peaks[:,None]+np.array([-10,-5,5,10])[None,:])])
m=E.Model(grid,n=100);ii=np.searchsorted(grid,peaks);near=np.min(abs(grid[:,None]-peaks[None,:]),axis=1)<=10
kref=np.interp(grid,peaks,abs(m.zt[ii]))
# retain target note transfer, improve strongest leakage across band including
# low mean flow. Target costs not hard limits or measured SPL.
goal=np.minimum(-25,E.db(m.gb[ii],m.gt[ii])+4.)
p0=np.r_[start['main'],start['termination']]
lo=np.r_[np.full(R.N,3.6),1.30,np.array(E.B2)[:,0]]
hi=np.r_[np.full(R.N,10.),1.46,np.array(E.B2)[:,1]]
def residual(v):
    p=v[:R.N+1];x=v[R.N+1:]
    main=R.main_matrix(m,p,n=100)
    res=[]
    for q,weight in [(5e-5,.85),(2e-4,1.),(4e-4,.65)]:
        z,g=m.eval(x,'E2',q,main=main)
        r=z[ii]/m.zt[ii];db=E.db(g,m.gt);er=(z-kref)/(z+kref)-(m.zt-kref)/(m.zt+kref)
        res.extend(weight*np.r_[3*np.log(abs(r)),4*np.angle(r),
                       7*np.maximum(abs(np.log(abs(r)))-np.log(1.2),0),
                       5*np.maximum(abs(np.angle(r))-.349,0),
                       .8*er[near].real,.8*er[near].imag,
                       .15*np.maximum(db[ii]-goal,0),.05*np.maximum(db+17,0),
                       .3*max(0,db.max()+16)])
    dc=R.full_dc(p,x,'E2')
    stress=R.full_dc(p,x,'E2',stress=True)
    res.extend(np.r_[.15*np.diff(p[:R.N],2),.012*(p[:R.N]-R.BASE[:R.N]),
                     .07*max(dc-160,0),.05*max(stress-225,0),.045*max(E.volume(x,'E2')-128,0)])
    return np.asarray(res)
res=least_squares(residual,np.clip(p0,lo+1e-8,hi-1e-8),bounds=(lo,hi),max_nfev=95,x_scale='jac',ftol=2e-6,xtol=2e-6)
p=res.x[:R.N+1];x=res.x[R.N+1:];main=R.main_matrix(dense,p)
out=dict(status='1D engineering screen only',kind='E2R',main=p.tolist(),termination=x.tolist(),cost=float(2*res.cost),
    dc_Pa=R.full_dc(p,x,'E2'),stress_dc_Pa=R.full_dc(p,x,'E2',stress=True),
    main_cc=R.mainvol(p),termination_cc=E.volume(x,'E2'),
    report=E.report(dense,x,'E2',main=main),
    flow_curve=[dict(flow_Lps=q*1e3,dc_Pa=R.full_dc(p,x,'E2',q),stress_dc_Pa=R.full_dc(p,x,'E2',q,True)) for q in [.00005,.0001,.0002,.0003,.0005]],
    sensitivity={str((q,c,d)):E.report(dense,x,'E2',q,c,d,main=main) for q,c,d in [(.00005,1,1),(.0004,1,1),(.0002,.5,1),(.0002,1.5,1),(.0002,1,.5),(.0002,1,1.5)]})
(HERE/'e03_robust_results.json').write_text(json.dumps(out,indent=2)+'\n')
print('cost',out['cost'],'DC',out['dc_Pa'],'stress',out['stress_dc_Pa'],'volume',out['main_cc']+out['termination_cc'],'worst',out['report']['band_worst_dB'],flush=True)
print([(round(a['same_f_ratio'],2),round(a['phase_deg'],1),round(a['transfer_dB'],1)) for a in out['report']['rows']],flush=True)
print('sensitivity',[(k,v['band_worst_dB']) for k,v in out['sensitivity'].items()],flush=True)
