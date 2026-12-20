"""Preserve J16-1 E response, restore f above 760 Hz. Linux."""
from joint_fit import *
from trim_range import trial
from scipy.optimize import least_squares
start=json.loads((root/'trim16_-1.json').read_text())
x=np.r_[start['main'],list(start['termination'].values())]
def fit(w):
    m=C.E.Model(np.arange(180,1251,3))
    def ev(a):return C.evaluate(m,a[:-10],a[-10:],n=100)[0]
    z=ev(x);f=ev(x0)
    a=np.clip((m.f-625)/130,0,1)
    goal=z+(f-z)*a
    scale=np.r_[np.ones(16)*.25,.003,.15,4,0,1,6,0,1,5,.3,3]
    idx=scale>0
    def make(y):
        p=x.copy();p[idx]+=scale[idx]*y;return p
    def cost(y):
        p=make(y)
        err=(ev(p)-goal)/(abs(goal)+1e6)*(1+a*w)
        return np.r_[err.real,err.imag,.04*y,100*max(0,ratio(p,.0004)-1.05)]
    ub=(np.r_[np.full(16,10),1.42,11,135,400,20,160,400,20,170,4,99]-x)[idx]/scale[idx]
    result=least_squares(cost,np.zeros(idx.sum()),bounds=(-2,np.minimum(2,ub)),max_nfev=18)
    return design(make(result.x))
if __name__=='__main__':
    with get_context('fork').Pool(4) as pool:
        for i,d in enumerate(pool.map(fit,[0,1,3,7])):
            (root/f'high{i}.json').write_text(json.dumps(d))
