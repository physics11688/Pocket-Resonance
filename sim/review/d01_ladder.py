"""Distributed side-cavity ladder D01: 1-D screening, not a 3-D/CAD model.

Each of N cells is half a round through-duct, tee to a short round neck and
closed cylindrical chamber, half through-duct. All mean flow goes to the
C02 bleed/muffler; only oscillatory flow goes into side chambers.
The branch neck "effective length" includes an assumed junction correction.
The calculation does NOT model 3-D junction flow, packaging, or sound SPL.
"""
import sys,json,time
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'sim'))
import acoustics as A
import opt_v02_bore as O

C02=json.loads((ROOT/'sim/results/v02_bore.json').read_text())['x']
C02=np.array(C02)
_r02,_l02=O.profile(C02)
C02_VOL=float(np.sum(np.pi*_r02**2*_l02)*1e6)
N=16
NC=8
NECK_R=6.e-3
NECK_PHYS=.004
NECK_EFF=.009
CH_R=.011
QFLOW=.0002
# Same end as C02; varying it is a future study.
P=dict(bore_d=.01,L=.1,bleed_d=C02[-2]*1e-3,bleed_L=C02[-1]*1e-3,U0=QFLOW,ch_d=.042,ch_L=.072,out_d=.0025,out_L=.0025,n_out=7,R_out=2e6)

def smooth(x):
    return np.interp((np.arange(N)+.5)/N,np.linspace(0,1,NC),x)

def geometry(x,length):
    a=smooth(x[:NC])*1e-3
    v=smooth(x[NC:])*1e-6
    return a, v, length/N

def volume(x,length):
    a,v,l=geometry(x,length)
    return (np.sum(np.pi*a*a*l+v)+N*np.pi*NECK_R**2*NECK_PHYS)*1e6

def flow(x,length,q=QFLOW):
    a,v,l=geometry(x,length)
    return sum(O.pipe_drop(q,2*r,l) for r in a)+O.pipe_drop(q,P['bleed_d'],P['bleed_L'],1)+O.pipe_drop(q/7,P['out_d'],P['out_L'],1)+q*P['R_out']

def tube(w,a,l,loss=1.):
    # broadcast cell axis and freq axis; common Keefe approximation.
    rv=a*np.sqrt(A.RHO*w/A.ETA)
    z=A.RHO*A.C/(np.pi*a*a)*(1+loss*(1-1j)*.369/rv)
    g=w/A.C*(loss*1.045/rv+1j*(1+loss*1.045/rv))
    h=g*l
    return z,np.cosh(h),np.sinh(h)

class Model:
    def __init__(self,f):
        self.f=np.asarray(f);self.w=2*np.pi*self.f
        self.mp=A.mouthpiece(self.w)
        _,self.zend,self.urad=A.device_parts(self.w,P)
        self.neck=tube(self.w,NECK_R,NECK_EFF)
    @staticmethod
    def step(z,zz,ch,sh):
        den=ch+sh*z/zz
        return (ch*z+zz*sh)/den, den
    def eval(self,x,L,loss=1.,neck_eff=NECK_EFF,rad=CH_R):
        a,v,l=geometry(x,L); w=self.w[None,:]
        zz,ch,sh=tube(w,a[:,None],l*.5,loss)
        zc,cc,sc=tube(w,rad,v[:,None]/(np.pi*rad**2),loss)
        zb=zc*cc/sc # rigid closed chamber
        zn,cn,sn=self.neck if loss==1. and neck_eff==NECK_EFF else tube(self.w,NECK_R,neck_eff,loss)
        zb,_=self.step(zb,zn,cn,sn)
        z=self.zend.copy()
        # transfer of flow from input to terminal. Acoustics positive downstream.
        den_total=np.ones_like(z)
        for i in range(N-1,-1,-1):
            z,d=self.step(z,zz[i],ch[i],sh[i]);den_total*=d
            y=1+z/zb[i]
            z=z/y;den_total*=y
            z,d=self.step(z,zz[i],ch[i],sh[i]);den_total*=d
        # short smooth receiver, same geometry as C02.
        t=A.mm(self.mp,A.cone(self.w,4.4e-3,a[0],.01,n=5))
        z,up=A.zin_and_uout(t,z)
        # up = downstream flow per upstream pressure; den_total = Ufront/Uend.
        return z,self.urad*self.zend*up/den_total

def ref(f):
    w=2*np.pi*f
    t,z,_=A.trumpet(w);return A.zin_and_uout(t,z)[0],A.zin_and_uout(t,z)[1]

def select(f,z,aim):
    p=find_peaks(abs(z),prominence=.1e6)[0]
    if not len(p):return np.full(len(aim),-1,int),p
    # Unique disjoint assignment in log-frequency windows; each actual peak can be chosen once.
    bounds=np.r_[aim[0]**2/np.sqrt(aim[0]*aim[1]),np.sqrt(aim[:-1]*aim[1:]),aim[-1]**2/np.sqrt(aim[-2]*aim[-1])]
    ix=[]
    for a,b,t in zip(bounds[:-1],bounds[1:],aim):
        j=p[(f[p]>=a)&(f[p]<b)]
        ix.append(j[np.argmin(abs(np.log(f[j]/t)))] if len(j) else -1)
    return np.array(ix),p

F=np.arange(100.,1100.01,.25)
ZT,UT=ref(F)
AIM0=116.5*np.arange(2,9)
idx,_=select(F,ZT,AIM0)
AIM=F[idx];REF=abs(ZT[idx])
ZC,UC=O.radiated(C02,2*np.pi*F)
IC,_=select(F,ZC,AIM)
MODEL=Model(F)

def metrics(x,L,loss=1.,neck_eff=NECK_EFF,rad=CH_R):
    z,u=MODEL.eval(x,L,loss,neck_eff,rad)
    return report(z,u,volume(x,L),flow(x,L),x,L)

def report(z,u,vol,dc,x,L):
    ix,p=select(F,z,AIM)
    rows=[]
    for i,j in enumerate(ix):
        if j<0:
            rows.append(dict(f_Hz=None,cents=None,ratio=0.,Q=None,outlet_dB=None,phase_deg=None));continue
        th=abs(z[j])/np.sqrt(2)
        left=j;right=j
        while left>0 and abs(z[left])>th:left-=1
        while right<len(z)-1 and abs(z[right])>th:right+=1
        q=None
        if left<j<right and abs(z[left])<=th and abs(z[right])<=th:
            fl=np.interp(th,abs(z[left:left+2]),F[left:left+2]);fr=np.interp(th,abs(z[right-1:right+1])[::-1],F[right-1:right+1][::-1]);q=float(F[j]/(fr-fl))
        k=idx[i]
        db=20*np.log10(abs(u[k]*z[k]/(UT[k]*ZT[k])))
        rows.append(dict(f_Hz=float(F[j]),cents=float(1200*np.log2(F[j]/AIM[i])),ratio=float(abs(z[j])/REF[i]),Q=q,outlet_dB=float(db),phase_deg=float(np.angle(z[k],deg=True))))
    spur=[dict(f_Hz=float(F[j]),Z_MPa_s_m3=float(abs(z[j])/1e6)) for j in p if j not in ix and 170<F[j]<AIM[-1]**2/np.sqrt(AIM[-2]*AIM[-1]) and abs(z[j])>20e6]
    return dict(length_m=float(L),air_volume_cc=float(vol),dc_Pa=float(dc),rows=rows,spurious=spur,min_Re_Z=float(z.real.min()),x=None if x is None else x.tolist())

def score(r):
    rows=r['rows']
    if any(a['cents'] is None for a in rows):return 1e6+1e4*sum(a['cents'] is None for a in rows)
    ce=np.array([a['cents'] for a in rows]);rr=np.array([a['ratio'] for a in rows])
    return float(np.sum((ce/15)**2)+200*np.sum(np.maximum(.90-rr,0)**2)+10*np.sum(np.maximum(rr-1.5,0)**2)+sum(a['Z_MPa_s_m3']/10 for a in r['spurious'])+max(r['dc_Pa']-1000,0)*.05)

def init(L,scale=1.,vscale=1.):
    # homogenized slow-wave starting point. Cells discrete, so not exact.
    k=L/C02[6]
    r=np.interp(np.linspace(0,1,NC),np.linspace(0,1,6),C02[:6])*np.sqrt(k)*scale
    v=np.pi*(r*1e-3)**2*(L/N)*(1/k**2-1)*1e6*vscale
    return np.clip(np.r_[r,v],np.r_[[3.2]*NC,[.15]*NC],np.r_[[9.0]*NC,[15.]*NC])

def fit(L,x0,vol_limit,nfev=140):
    offsets=np.array([-.032,-.016,-.006,0,.006,.016,.032])
    fs=(AIM[:,None]*(1+offsets)).ravel()
    scale=np.repeat(REF,len(offsets))
    m=Model(fs)
    zr,_=ref(fs);target=(zr-scale)/(zr+scale)
    weight=np.tile([.55,.8,1.,1.5,1.,.8,.55],len(AIM))
    def residual(x):
        z,_=m.eval(x,L)
        e=((z-scale)/(z+scale)-target)*weight
        # Mild spatial regularisation and volume/pressure penalties.
        return np.r_[e.real,e.imag,
                     .015*np.diff(x[:NC],2),.012*np.diff(x[NC:],2),
                     max(0.,(volume(x,L)-vol_limit)/25.)*.35,
                     max(0.,(flow(x,L)-850)/500.)*.5]
    res=least_squares(residual,x0,bounds=(np.r_[[3.2]*NC,[.15]*NC],np.r_[[9.]*NC,[15.]*NC]),max_nfev=nfev,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    return res.x, float(np.linalg.norm(res.fun)),int(res.nfev)

def peak_fit(L,x0,vol_limit,nfev=160):
    # Distinct frequency windows sampled in cents, parabolic interpolation in
    # log magnitude. Refinement against dense sweeps is separate.
    cent=np.linspace(-100,100,51); step=cent[1]-cent[0]
    fs=(AIM[:,None]*2**(cent/1200)).ravel()
    m=Model(fs)
    def residual(x):
        z,_=m.eval(x,L)
        mag=np.log(np.maximum(abs(z.reshape(7,-1)),1.))
        j=np.argmax(mag,axis=1)
        ix=np.arange(7);jm=np.maximum(j-1,0);jp=np.minimum(j+1,len(cent)-1)
        a,b,c=mag[ix,jm],mag[ix,j],mag[ix,jp]
        den=a-2*b+c
        v=np.where((j>0)&(j<len(cent)-1)&(den<-1e-12),np.clip(.5*(a-c)/np.minimum(den,-1e-12),-.5,.5),0.)
        ce=cent[j]+v*step;rr=np.exp(b-.25*(a-c)*v)/REF
        # A weak second-order penalty discourages adjacent high contrast.
        reg=np.r_[.035*np.diff(x[:NC],2),.025*np.diff(x[NC:],2)]
        return np.r_[ce/12.,14*np.maximum(0,.91-rr),3*np.maximum(0,rr-1.6),
                     max(0.,(volume(x,L)-vol_limit)/15.)*1.5,
                     max(0.,(flow(x,L)-850)/300.),reg]
    res=least_squares(residual,x0,bounds=(np.r_[[3.2]*NC,[.15]*NC],np.r_[[9.]*NC,[15.]*NC]),max_nfev=nfev,ftol=1e-8,xtol=1e-8,gtol=1e-8)
    return res.x,float(np.linalg.norm(res.fun)),int(res.nfev)

def main():
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--lengths',nargs='+',type=float,default=[1.15,1.0,.85]);ap.add_argument('--nfev',type=int,default=100);ap.add_argument('--seeds',type=int,default=3);ap.add_argument('--out',default='d01_ladder_results.json')
    args=ap.parse_args()
    rng=np.random.default_rng(583)
    base=report(ZC,UC,C02_VOL,O.dc_drop(C02),None,C02[6]); data=dict(status='1D screening, not measured',C02_design=C02.tolist(),C02=base,targets_Hz=AIM.tolist(),constants=dict(n_cells=N,neck_radius_mm=6,neck_physical_length_mm=4,neck_effective_length_mm=9,chamber_radius_mm=11),candidates=[])
    out=Path(__file__).parent/args.out
    for L in args.lengths:
        for j in range(args.seeds):
            x0=init(L,[1.,.85,1.12][j%3],[1.,.95,1.1][j%3])
            if j>=3:x0=np.clip(x0*rng.uniform(.8,1.2,len(x0)),np.r_[[3.2]*NC,[.15]*NC],np.r_[[9.]*NC,[15.]*NC])
            t=time.monotonic();x,err,n=fit(L,x0,145.,args.nfev); x,err,n2=peak_fit(L,x,145.,args.nfev*2);n+=n2
            r=metrics(x,L);r.update(seed=j,score=score(r),fit_error=err,nfev=n,t_s=time.monotonic()-t)
            data['candidates'].append(r)
            print('L',L,'seed',j,'score',round(r['score'],1),'V',round(r['air_volume_cc']), 'DC',round(r['dc_Pa']),'cents',[None if a['cents'] is None else round(a['cents']) for a in r['rows']],'ratio',[round(a['ratio'],2) for a in r['rows']], 'time',round(r['t_s'],1),flush=True)
            out.write_text(json.dumps(data,indent=2)+'\n')
    best=min(data['candidates'],key=lambda r:r['score'])
    data['best']=best
    # Model-form/geometry sensitivity, compare without retuning.
    x=np.array(best['x']);L=best['length_m']
    data['sensitivity']={k:metrics(x,L,s,e) for k,s,e in [('half_wall',.5,NECK_EFF),('double_wall',2.,NECK_EFF),('neck_7mm',1.,.007),('neck_11mm',1.,.011)]}
    out.write_text(json.dumps(data,indent=2)+'\n')
    z,u=MODEL.eval(x,L)
    fig,ax=plt.subplots(2,1,figsize=(9,7),sharex=True,layout='constrained')
    for a,lab,co in [(ZT,'reference trumpet','0.45'),(ZC,'C02 latest','tab:blue'),(z,'D01 ladder','tab:orange')]:
        ax[0].plot(F,abs(a)/1e6,label=lab,color=co);ax[1].plot(F,np.angle(a,deg=True),label=lab,color=co)
    for a in ax:
        for f in AIM:a.axvline(f,color='.8',lw=.5)
        a.grid(alpha=.2);a.legend()
    ax[0].set(yscale='log',ylabel='|Z| (MPa s/m³)',title='D01 distributed side-cavity ladder: 1D prediction, not measured')
    ax[1].set(xlabel='Frequency (Hz)',ylabel='Phase (degrees)')
    fig.savefig(out.with_suffix('.png'),dpi=150)

if __name__=='__main__':main()
