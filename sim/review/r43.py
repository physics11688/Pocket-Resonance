from r41_shapes import *
from r42 import peak
from scipy.optimize import least_squares
base=options['C']
def design(v):
    m=copy.deepcopy(base)
    m['main'][:16]=(np.array(m['main'][:16])+v[:16]).tolist()
    m['main'][-1]+=float(.012*v[16])
    return m
def fit(constrained=False):
    hh=np.array([2,3,4,5,6,8])
    freq=(116.5*hh[:,None]+np.arange(-21,22,3)).ravel()
    if constrained:freq=np.r_[freq,np.arange(150,1450,8)]
    def drag(p):
        return np.mean(np.interp(np.linspace(0,15,240),np.arange(16),p[:-1])**-4.8)*p[-1]
    ref=L.impedance('trumpet',freq)
    def residual(v):
        z=response(freq/2**(2.5/1200),design(v))[0]
        e=np.log(z/ref)
        if constrained:
            e[90:]*=.45
            penalty=60*max(0,drag(design(v)["main"])/drag(base["main"])-1.015)
            return np.r_[e.real,e.imag,.22*v,penalty]
        return np.r_[e.real,e.imag,.22*v]
    lo=np.maximum(-1.2,4.85-np.array(base['main'][:16]))
    v=least_squares(residual,np.zeros(17),bounds=(np.r_[lo,-1],1.2),max_nfev=12).x
    return design(v)
def metrics(m):
    h=np.arange(60,1700,.25)
    ref=L.impedance('trumpet',h)
    z=response(h/2**(2.5/1200),m)[0]
    ix=np.arange(360,5560,4)
    w=np.clip(abs(ref[ix])/np.median(abs(ref[ix])),.2,20)
    db=np.sqrt(np.average((20*np.log10(abs(z[ix]/ref[ix])))**2,weights=w))
    p=peak(h,z)
    ph=np.angle((z/ref)[np.searchsorted(h,116.5*np.array([2,3,4,5,6,8]))],deg=True)
    def widths(x):
        a=abs(x)
        vals=[]
        for f0 in peak(h,x):
            j=np.searchsorted(h,f0)
            low=a<a[j]/np.sqrt(2)
            vals.append(float(.25*(j+np.where(low[j:])[0][0]-np.where(low[:j])[0][-1])))
        return np.array(vals)
    return dict(db=float(db),cent=(1200*np.log2(p/peak(h,ref))).round(2).tolist(),phase=ph.round(1).tolist(),width_ratio=(widths(z)/widths(ref)).round(2).tolist(),noise=noise(m),dc=run(m,0,43001))
if __name__=='__main__':
    a=fit()
    (root/'r43a.json').write_text(json.dumps(a,indent=2))
    for m in (base,a):print(metrics(m))
