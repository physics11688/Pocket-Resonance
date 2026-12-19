"""D02: compact bore vs a bore with two small tuning chambers.
Independent local optimization, common current C02 radiation/lip boundary.
No CAD/3D, no bend or tee loss. Physical comparisons need these corrections.
"""
import sys,json,time
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.special import jve
import d01_ladder as D
A,O=D.A,D.O
N=10
BRANCH_POS=(.4,.8)
BN_R=.005
BN_PHYS=.004
BN_EFF=.008
BC_R=.01
SEG=80
X02=np.r_[np.interp(np.linspace(0,1,N),np.linspace(0,1,6),D.C02[:6]),D.C02[6],D.C02[-2:]]
ROOT=Path(__file__).resolve().parent

def profile(x,n=SEG):
    return np.interp((np.arange(n)+.5)/n,np.linspace(0,1,N),x[:N])*1e-3,x[N]/n

def vol(x):
    a,l=profile(x);return np.sum(np.pi*a*a*l)*1e6+np.sum(x[N+3:])+len(x[N+3:])*np.pi*BN_R**2*BN_PHYS*1e6

def dc(x,q=.0002):
    a,l=profile(x);return sum(O.pipe_drop(q,2*r,l) for r in a)+O.pipe_drop(q,x[N+1]*1e-3,x[N+2]*1e-3,1)+O.pipe_drop(q/7,.0025,.0025,1)+2e6*q

def tube(w,a,l,exact=False):
    if not exact:return D.tube(w,a,l)
    qv=a*np.sqrt(-1j*w*A.RHO/A.ETA);qt=qv*np.sqrt(.71)
    fv=2*jve(1,qv)/(qv*jve(0,qv));ft=2*jve(1,qt)/(qt*jve(0,qt))
    rho=A.RHO/(1-fv);cp=(1+.4*ft)/(A.RHO*A.C**2)
    z=np.sqrt(rho/cp)/(np.pi*a*a);g=1j*w*np.sqrt(rho*cp)
    return z,np.cosh(g*l),np.sinh(g*l)

class Model:
    def __init__(self,f,n=SEG,exact=False,neck=BN_EFF):
        self.f=np.asarray(f);self.w=2*np.pi*self.f;self.n=n;self.mp=A.mouthpiece(self.w);self.exact=exact;self.neck=neck
        # End muffler except the varying bleed pipe: all same as C02.
        T=A.mm(A.cyl(self.w,.00125,.0025+.6*.00125),A.series_R(2e6*7))
        zh,self.uh=A.zin_and_uout(T,A.z_rad(self.w,.00125))
        self.zo=zh/7
        self.zch,self.uch=A.zin_and_uout(A.cyl(self.w,.021,.072),self.zo)
        self.ur_ch=self.uch*self.zo*self.uh*7
    def eval(self,x):
        a,l=profile(x,self.n);w=self.w[None,:];exact=self.exact
        # All lossy propagation in the main bore (and branches) can be replaced
        # by exact Bessel functions, MP and shared end remain unchanged.
        zz,ch,sh=tube(w,a[:,None],l,exact)
        ab=x[N+1]*.0005;lb=x[N+2]*.001
        b,c,s=tube(self.w,ab,lb+.6*ab,exact)
        z,d=D.Model.step(self.zch+A.RHO*D.QFLOW/(np.pi*ab*ab)**2,b,c,s)
        den=d.copy();zend=z.copy()
        bv=x[N+3:]
        br={}
        for pos,v in zip(BRANCH_POS,bv):
            cb,chb,shb=tube(self.w,BC_R,v*1e-6/(np.pi*BC_R**2),exact)
            zc=cb*chb/shb
            zn,cn,sn=tube(self.w,BN_R,self.neck,exact)
            br[int(pos*self.n)],_=D.Model.step(zc,zn,cn,sn)
        for i in range(self.n-1,-1,-1):
            z,d=D.Model.step(z,zz[i],ch[i],sh[i]);den*=d
            if i in br:
                q=1+z/br[i];z=z/q;den*=q
        tm=A.mm(self.mp,A.cone(self.w,.0044,a[0],.01,n=5))
        z,up=A.zin_and_uout(tm,z)
        # U through bleed = U input of bore / cascade den.
        return z,self.zch*self.ur_ch*up/den

# Compare with same baseline using full dense grid.
def report(x,n=160,exact=False,neck=BN_EFF):
    m=Model(D.F,n,exact,neck);z,u=m.eval(x)
    r=D.report(z,u,vol(x),dc(x),x,x[N])
    r['score']=D.score(r)
    return r

def fit(x0,vlim,branch,nfev=180,dc_limit=650):
    cents=np.linspace(-60,60,25);step=cents[1]-cents[0]
    fs=(D.AIM[:,None]*2**(cents/1200)).ravel();m=Model(fs)
    ix=np.arange(7)
    def residual(x):
        z,_=m.eval(x)
        mag=np.log(np.maximum(abs(z.reshape(7,-1)),1.))
        j=np.argmax(mag,axis=1);a,b,c=mag[ix,np.maximum(j-1,0)],mag[ix,j],mag[ix,np.minimum(j+1,len(cents)-1)]
        h=a-2*b+c
        v=np.where((j>0)&(j<len(cents)-1)&(h<-1e-12),np.clip(.5*(a-c)/np.minimum(h,-1e-12),-.5,.5),0.)
        ce=cents[j]+step*v;rr=np.exp(b-.25*(a-c)*v)/D.REF
        return np.r_[ce/12.,18*np.maximum(0,.94-rr),5*np.maximum(0,rr-1.45),
                     2.*max(0.,(vol(x)-vlim)/15),3*max(0.,(dc(x)-dc_limit)/150),.035*np.diff(x[:N],2)]
    lo=np.r_[[3.2]*N,1.18,4.5,120.,[.20]*branch];hi=np.r_[[9.]*N,1.50,5.6,260.,[14.]*branch]
    s=np.r_[[1.]*N,.1,.5,50.,[5.]*branch]
    res=least_squares(residual,np.clip(x0,lo,hi),bounds=(lo,hi),x_scale=s,max_nfev=nfev,ftol=1e-9,xtol=1e-9,gtol=1e-9)
    return res.x,int(res.nfev),float(np.linalg.norm(res.fun))

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--nfev',type=int,default=120);ap.add_argument('--out',default='d02_compact_results.json');ap.add_argument('--dc-limit',type=float,default=650.);args=ap.parse_args()
    out=ROOT/args.out
    baseline=D.report(D.ZC,D.UC,D.C02_VOL,O.dc_drop(D.C02),D.C02,D.C02[6])
    data=dict(status='1D predictions; no physical or 3D test',C02=baseline,candidates=[],branch_pos=BRANCH_POS,branch_neck_radius_mm=BN_R*1e3,branch_neck_physical_length_mm=BN_PHYS*1e3,branch_neck_effective_length_mm=BN_EFF*1e3,branch_chamber_radius_mm=BC_R*1e3)
    for n in [0,2]:
        x=np.r_[X02,[1.]*n]
        # Continuation from C02 rather than unrelated random designs.
        for lim in [160,140,120,100,85,70]:
            t=time.monotonic();x,it,err=fit(x,lim,n,args.nfev,args.dc_limit)
            r=report(x);r.update(volume_limit_cc=lim,n_branches=n,nfev=it,fit_error=err,elapsed=time.monotonic()-t)
            data['candidates'].append(r)
            print('branches',n,'lim',lim,'V',round(r['air_volume_cc']), 'DC',round(r['dc_Pa']),'cents',[None if a['cents'] is None else round(a['cents'],1) for a in r['rows']], 'ratios',[round(a['ratio'],2) for a in r['rows']],'score',round(r['score'],1),'time',round(r['elapsed'],1),flush=True)
            out.write_text(json.dumps(data,indent=2)+'\n')
    # Acceptance: all seven peaks, +/-20 cents, >=0.85x reference and <=1.6x,
    # no additional >20 MPa s/m3 peak between 170 and 1100 Hz, DC <= 850 Pa.
    def acceptable(r):
        return all(a['cents'] is not None and abs(a['cents'])<=20 and .85<=a['ratio']<=1.6 for a in r['rows']) and not r['spurious'] and r['dc_Pa']<=args.dc_limit+15
    candidates=[r for r in data['candidates'] if acceptable(r)]
    data['thresholds']=dict(cents=20,min_ratio=.85,max_ratio=1.6,dc_Pa=args.dc_limit+15)
    data['accepted_count']=len(candidates)
    best=min(candidates,key=lambda r:r['air_volume_cc']) if candidates else min(data['candidates'],key=lambda r:r['score'])
    data['best']=best
    x=np.array(best['x'])
    data['convergence']={str(n): report(x,n) for n in [80,160,320]}
    data['independent_bessel_bore']=report(x,160,True)
    if best['n_branches']:
        data['branch_end_sensitivity']={str(e):report(x,160,False,e) for e in [.006,.010]}
    out.write_text(json.dumps(data,indent=2)+'\n')
    print('best',best['n_branches'],best['air_volume_cc'],best['score'],'accepted',len(candidates),flush=True)

if __name__=='__main__':main()
