"""Linearize the exact discrete lip update about steady flow, using the simulated FIR."""
from r18 import *
from scipy.optimize import brentq,root as solve
def pole(z,fl,pm,guess):
    w=2*np.pi*fl
    mu=L.LIP['mu300']*300/fl
    Q,h,b=[L.LIP[k] for k in ('Ql','h0','b')]
    def flow(d):return b*(h+d/(mu*w*w))*np.sqrt(2*d/L.RHO)
    d=brentq(lambda d:d+z.sum()*flow(d)-pm,0,pm*2)
    t=np.arange(len(z))/L.FS
    def residual(v):
        s=v[0]+2j*np.pi*v[1]
        Z=z@np.exp(-s*t)
        D=2*(np.cosh(s/L.FS)-1)*L.FS**2+w/Q*L.FS*(1-np.exp(-s/L.FS))+w*w
        r=1+Z*(flow(d)/(2*d)+b*np.sqrt(2*d/L.RHO)/(mu*D))
        return [r.real,r.imag]
    a=solve(residual,[18,guess])
    assert np.linalg.norm(residual(a.x))<1e-6 and abs(a.x[1]-guess)<45
    return a.x
if __name__=='__main__':
    for n,m in models.items():
        init(n,m)
        for i,f in [(5,600),(6,720),(7,835),(7,940)]:
            print(n,i,pole(L._Z[n],116.5*i*.815,2050,f))
