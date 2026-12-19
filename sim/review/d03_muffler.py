"""D03 two-stage attenuator attached to D02 or C02. 1D only.
Two through chambers with a broad interconnect and shared resistive budget
(R1 + R2 = 2e6). Optimize attenuator air volume, input impedance, and outlet
acoustic transfer; no jet noise, structural radiation, bends, or measured SPL.
"""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import differential_evolution
import d02_compact as B
D,A,O=B.D,B.A,B.O
OUT=Path(__file__).parent
X=np.array(json.loads((OUT/'d02_compact_results.json').read_text())['best']['x'])
V0=.072*np.pi*.021**2*1e6
# C02 and D02 must have exactly equal outlet geometry in this comparison.
# Main bore fixed, D03 only replaces the muffler after bleed.

class Model:
    def __init__(self,f,base=X,n=160):
        self.f=np.asarray(f);self.w=2*np.pi*self.f
        self.x=base
        a,l=B.profile(base,n)
        self.main=A.chain([A.mouthpiece(self.w),A.cone(self.w,.0044,a[0],.01,n=5)]+[A.cyl(self.w,k,l) for k in a])
        ab=base[B.N+1]*.0005;lb=base[B.N+2]*.001
        self.bleed=A.chain([A.cyl(self.w,ab,lb+.6*ab),A.series_R(A.RHO*D.QFLOW/(np.pi*ab**2)**2)])
        self.rad=A.z_rad(self.w,.00125)
        self.hole=A.cyl(self.w,.00125,.004)
        self.base=self.eval_single()
    def calc(self,T,foam):
        h=A.mm(self.hole,A.series_R(foam*7))
        zh,uh=A.zin_and_uout(h,self.rad)
        zo=zh/7
        t=A.chain([self.main,self.bleed,T])
        z,uo=A.zin_and_uout(t,zo)
        return z,uo*zo*uh*7
    def eval_single(self):
        t=A.cyl(self.w,.021,.072)
        return self.calc(t,2e6)
    def eval(self,x,correction=1.):
        vol1,vol2,d,l,share,rad1,rad2=x
        r1,r2=rad1*1e-3,rad2*1e-3;a=d*.0005
        # two expansion junctions, effective length correction assumed .6a each.
        mats=[A.cyl(self.w,r1,vol1*1e-6/(np.pi*r1*r1)),
              A.cyl(self.w,a,l*.001+correction*1.2*a),
              A.series_R(2e6*share),
              A.cyl(self.w,r2,vol2*1e-6/(np.pi*r2*r2))]
        return self.calc(A.chain(mats),2e6*(1-share))

def vol(x):
    return x[0]+x[1]+np.pi*(x[2]*.0005)**2*x[3]*.001*1e6

def dc(x,q=D.QFLOW):
    # K=2: entry+exit loss at interconnect, not validated; same baseline foam.
    return B.dc(X,q)+O.pipe_drop(q,x[2]*.001,x[3]*.001,2.)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--maxiter',type=int,default=120);ap.add_argument('--out',default='d03_muffler_results.json');ap.add_argument('--max-delta',type=float,default=3.);args=ap.parse_args()
    # Evaluate approximate response over the whole band, penalize new leakage
    # peaks rather than just comparing at notes.
    f=np.unique(np.r_[np.arange(170.,965.,4),D.AIM])
    model=Model(f,n=80);z0,u0=model.base
    scale=np.interp(f,D.AIM,D.REF)
    g0=np.maximum(abs(u0*z0),1e-12)
    def loss(x):
        z,u=model.eval(x)
        db=20*np.log10(np.maximum(abs(u*z),1e-15)/g0)
        ez=(z-scale)/(z+scale)-(z0-scale)/(z0+scale)
        # Hardest constraints: no substantial input-Z change/attenuation loss
        # anywhere in the playing band; DC ceiling 720 Pa. Then minimise volume.
        return float(vol(x)+1500*np.mean(abs(ez)**2)+100*np.max(abs(ez))**2+
                     6*np.mean(np.maximum(db-1.,0)**2)+25*np.max(np.maximum(db-args.max_delta,0))**2+
                     .3*max(dc(x)-720,0)**2)
    bounds=[(8,80),(6,45),(5.5,12),(10,150),(.0,.75),(14,21),(11,18)]
    rs=[]
    for seed in [23,59,113]:
        result=differential_evolution(loss,bounds,maxiter=args.maxiter,popsize=10,seed=seed,polish=True,tol=1e-5)
        x=result.x;z,u=model.eval(x)
        db=20*np.log10(np.maximum(abs(u*z),1e-15)/g0)
        print('seed',seed,'V',round(vol(x),1),'dc',round(dc(x),1),'delta max',round(db.max(),1),'cost',round(result.fun,1),'x',x,flush=True)
        rs.append(dict(x=x.tolist(),cost=float(result.fun),muffler_air_cc=float(vol(x)),dc_Pa=float(dc(x)),max_leak_delta_dB=float(db.max())))
    best=min(rs,key=lambda r:r['cost']);x=np.array(best['x']);m=Model(D.F);z,u=m.eval(x)
    sb=D.report(*m.base,V0+B.vol(X),B.dc(X),None,X[B.N])
    r=D.report(z,u,B.vol(X)+vol(x),dc(x),None,X[B.N])
    dr=20*np.log10(np.maximum(abs(u*z),1e-30)/np.maximum(abs(m.base[0]*m.base[1]),1e-30))
    fr=(D.F>=170)&(D.F<965)
    data=dict(status='1D passive prediction only',base_design=X.tolist(),base_single_muffler_cc=V0,
        candidates=rs,best=best,base=sb,D03=r,leak_delta_band_dB=dict(max=float(dr[fr].max()),median=float(np.median(dr[fr]))),
        sensitivity={})
    for corr in [.5,1.5]:
        z1,u1=m.eval(x,corr)
        dd=20*np.log10(np.maximum(abs(u1*z1),1e-30)/np.maximum(abs(m.base[0]*m.base[1]),1e-30))
        data['sensitivity'][str(corr)]=dict(report=D.report(z1,u1,B.vol(X)+vol(x),dc(x),None,X[B.N]),max_leak_delta=float(dd[fr].max()))
    (OUT/args.out).write_text(json.dumps(data,indent=2)+'\n')
    print('dense band',data['leak_delta_band_dB'],'ratios',[round(a['ratio'],2) for a in r['rows']],'cents',[round(a['cents'],1) if a['cents'] is not None else None for a in r['rows']],flush=True)

if __name__=='__main__':main()
