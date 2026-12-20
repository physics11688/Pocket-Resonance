"""Standalone C08 transmission lines with explicit R11B branch positions."""
import numpy as np,json,sys,copy
from pathlib import Path
from multiprocessing import get_context
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent))
import acoustics as A, lip_sim as L, loud_proxy as LP
FLOW=.0002
K_IN,K_OUT=.05,1/1.6**4+.2*(1-1/1.6**4)
def tube(w, d, L, flow=FLOW):
    """bell-mouth inlet + cylinder L + 5 deg diffuser; lengths in mm."""
    a = d * .0005
    return A.chain([A.cone(w, 1.5 * a, a, .75 * d * .001), A.cyl(w, a, L * .001),
                    A.cone(w, a, 1.6 * a, 3.43 * d * .001),
                    A.series_R((K_IN + K_OUT) * A.RHO * flow / (np.pi * a * a) ** 2)])



def absorber(w, d, L):
    """Flow-free dead-end narrow tube (closed far end) shunted at the bore's
    closed end: viscothermal loss damps the upper resonances like the bell's
    radiation would, without adding ANY static resistance.  d, L in mm."""
    T = A.cyl(w, d * .0005, L * .001)
    y = T[1, 0] / T[0, 0]                     # input admittance, closed end
    one, zero = np.ones_like(w, dtype=complex), np.zeros_like(w, dtype=complex)
    return np.array([[one, zero], [y, one]])




def loop(job):
    name,i,pm,r,direction=job
    fl=116.5*i*r
    fs=L.FS
    shifts=[direction*s for s in (100,200,300,400,500,600,500,400,300,200,100,0)]
    start=round(.8*fs); ramp=round(.05*fs); block=round(.21*fs)
    cents=np.zeros(start+block*len(shifts))
    prev=0
    for j,s in enumerate(shifts):
        k=start+block*j
        cents[k:k+ramp]=np.linspace(prev,s,ramp,endpoint=False)
        cents[k+ramp:k+block]=s
        prev=s
    omega=2*np.pi*fl*2**(cents/1200)
    z=L.impulse(name); K=len(z);zr=z[1:][::-1].copy();z0=z[0]
    U=np.zeros(len(cents)+K);p=np.zeros(len(cents))
    dt=1/fs;nr=int(.02*fs)
    mu=L.LIP['mu300']*300/fl
    Ql,h0,b=[L.LIP[x] for x in ('Ql','h0','b')]
    h,v=h0,0.;sq=np.sqrt(2/L.RHO)
    for j,wl in enumerate(omega):
        pmi=pm*min(1.,j/nr)
        hist=zr@U[j+1:j+K]
        k=b*max(h,0.)*sq;D=pmi-hist
        x=(-z0*k+np.sqrt((z0*k)**2+4*abs(D)))/2
        ui=k*x if D>=0 else -k*x
        U[j+K]=ui
        p[j]=z0*ui+hist
        v+=dt*((pmi-p[j])/mu-wl/Ql*v-wl*wl*(h-h0))
        h+=v*dt
    assert np.isfinite(p).all()
    flow=U[K:]
    def feedback(a,b):
        return [float(p[a:b].std()),float(flow[a:b].mean()*1000)]
    out=[]
    for end in range(start,len(p)+1,block):
        f,rms,_=L.analyse(p[end-round(.15*fs):end],pm)
        out.append(float(f) if f and rms>=50 else None)
    return dict(hz=out,early=feedback(882,1764),late=feedback(start-6615,start))

def response(f,m,key=None):
    w=2*np.pi*f
    p=m['main']
    r=np.interp((np.arange(160)+.5)/160,np.linspace(0,1,len(p)-1),p[:-1])*.001
    t=list(m['termination'].values())
    pipes=[A.cyl(w,v,p[-1]/160) for v in r]
    pipes.insert(m.get('stub_section',160),absorber(w,*t[8:]))
    if key:pipes.insert(key[0],absorber(w,*key[1:]))
    for i,R in enumerate(m['chamber_r_mm']):
        a=R*.001
        pipes.extend([tube(w,*t[i*3:i*3+2]),A.cyl(w,a,t[i*3+2]*1e-6/(np.pi*a*a))])
    a=t[6]*.0008
    T=A.chain([A.mouthpiece(w),A.cone(w,.0044,r[0],.01,n=5)]+pipes+[tube(w,*t[6:8]),A.cyl(w,a,.6*a)])
    z,u=A.zin_and_uout(T,A.z_rad(w,a))
    return z,abs(u*z)
def job(k):
    n,i,p,r=k
    x,_=L.simulate(n,116.5*i*r,p,T=.8)
    f,rms,_=L.analyse(x,p)
    amp=x.reshape(-1,441).std(axis=1)
    j=np.flatnonzero(np.convolve((amp>=.9*rms).astype(int),np.ones(3),'valid')==3)
    return [float(1200*np.log2(f/(116.5*i))) if f and rms>=50 else None,int(j[0]*10) if len(j) and rms>=50 else None]
if __name__=='__main__':
    c=json.loads((root.parent/'results/c19.json').read_text())
    b=json.loads((root/'r11b_fit.json').read_text())
    f=LP.freqs()
    T,z,_=A.trumpet(2*np.pi*f)
    x,y=A.zin_and_uout(T,z)
    grid=np.fft.rfftfreq(L.NFFT,1/L.FS);grid[0]=.5
    keys=[(i,p,r) for i in (2,3,7,8) for p in (1950,3150) for r in (.76,.80,.84)]
    out=dict(keys=keys)
    for n,d in [('trumpet',0),('R11B',0),('C19',0),('C25',.25),('C50',.5)]:
        loud=None
        if n!='trumpet':
            m,k=(b['model'],b['key']) if n=='R11B' else (copy.deepcopy(c),None)
            m['termination']['bleed_d_mm']+=d
            L._Z[n]=np.fft.irfft(response(grid,m,k)[0],L.NFFT)[:L.NFFT//2]
            loud=float(max(LP.rel_dBA(f,response(f,m,k)[1],abs(x*y))))
        with get_context('fork').Pool(6) as pool:
            rows=pool.map(job,[(n,*k) for k in keys])
            sweeps=pool.map(loop,[(n,3,p,r,1) for p in (1950,3150) for r in (.75,.77)])
        out[n]=dict(loud=loud,rows=rows,sweeps=[h['hz'] for h in sweeps])
        print(n,loud,flush=True)
        (root/'r14_acoustic.json').write_text(json.dumps(out,allow_nan=False))
