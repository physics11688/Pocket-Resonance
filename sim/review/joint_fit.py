"""Joint 1D search, not a fabrication specification. Run with default env."""
from trim_range import A, Path, np, json, get_context
import opt_c08_lowres as C
from scipy.optimize import least_squares
root=Path(__file__).resolve().parent
base=json.loads((root/'bore_balance.json').read_text())['validation']['results']['f']['design']
C.CH_R1,C.CH_R2=base['chamber_r_mm']
x0=np.r_[base['main'],list(base['termination'].values())]
def design(x):
    return dict(base,main=x[:-10].tolist(),termination=dict(zip(base['termination'],x[-10:])))
def ratio(x,q):
    return (A.R.mp(q)+C.dc(x[:-10],x[-10:],q))/(A.R.mp(q)+A.R.trumpet(q))
def fit(job):
    v,w=job
    dense=C.E.Model(np.arange(170,1000,.5))
    peaks=[dense.f[np.argmax(abs(dense.zt)*(abs(dense.f-f)<45))] for f in C.E.TARGET]
    grid=np.r_[(np.array(peaks)[:,None]+[-9,-3,0,3,9]).ravel(),np.arange(170,1601,4)]
    m=C.E.Model(grid)
    z0=C.evaluate(m,x0[:-10],x0[-10:],n=80)[0]
    weight=np.exp(-((grid-peaks[3])/39)**4)
    goal=z0+(m.zt-z0)*weight*.87
    def residual(x):
        z,g=C.evaluate(m,x[:-10],x[-10:],n=80)
        dz=(z-goal)/(abs(goal)+1e6)
        dz[:35]*=np.repeat([8,8,8,5,8,8,8],5)
        leak=np.maximum(C.E.db(g,m.gt)+10,0)*w
        return np.r_[dz.real,dz.imag,leak,[(ratio(x,q)-1)*45 for q in C.QS],
                     (x[-8]+x[-5]-480)*v,(x-x0)/scale*.35]
    scale=np.r_[np.ones(16),.02,2,30,120,3,35,120,3,35,1,12]
    lo=np.maximum(x0-scale*1.6,np.r_[np.full(16,4.5),1.32,8,40,120,12,45,120,13,45,1.6,65])
    hi=np.minimum(x0+scale*1.6,np.r_[np.full(16,10.),1.42,14,155,400,20,160,400,20,170,5,120])
    result=least_squares(residual,x0,bounds=(lo,hi),x_scale=scale,max_nfev=26)
    return design(result.x)
if __name__=='__main__':
    with get_context('fork').Pool(6) as pool:
        for i,d in enumerate(pool.map(fit,[(v,w) for v in (.006,.018,.038) for w in (.055,.14)])):
            (root/f'joint_{i+12}.json').write_text(json.dumps(d))
