from r31 import *
from scipy.optimize import least_squares, brentq

def fit(i,cent=0):
    z=L.impulse('trumpet')
    pm=minimum[i-2]
    f=116.5*i*2**(cent/1200)
    s=2j*np.pi*f
    Z=z@np.exp(-s*np.arange(len(z))/L.FS)
    b=.012
    h=gap[i-2]*.001
    def error(v):
        w=2*np.pi*v[0]*f
        mu=v[1]
        def flow(d):return b*(h+d/(mu*w*w))*np.sqrt(2*d/L.RHO)
        d=brentq(lambda d:d+z.sum()*flow(d)-pm,0,pm*2)
        D=2*(np.cosh(s/L.FS)-1)*L.FS**2+w/20*L.FS*(1-np.exp(-s/L.FS))+w*w
        r=1+Z*(flow(d)/(2*d)+b*np.sqrt(2*d/L.RHO)/(mu*D))
        return [r.real,r.imag]
    a=min((least_squares(error,[v,9],bounds=([.55,.2],[1.1,60])) for v in (.8,.95,.99)),key=lambda x:x.cost)
    return [*a.x,float(np.linalg.norm(a.fun))]
if __name__=='__main__':
    for c in (0,20,30,40,50):print(c,np.round([fit(i,c) for i in (2,4,6)],3))
