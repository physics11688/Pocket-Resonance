"""Two temperature zones. Passive sensitivity only. Fresh process."""
from joint_fit import *
import sys
air=C.A
original=air.C,air.RHO,air.ETA
def set_temp(t):
    k=(273.15+t)/298.15
    air.C,air.RHO,air.ETA=original[0]*k**.5,original[1]/k,original[2]*k**1.5*408.55/(273.15+t+110.4)
def interval(z,grid):
    y=np.log(abs(z.reshape(grid.shape)))
    i=np.arange(2);j=y.argmax(axis=1)
    assert min(j)>0 and max(j)<grid.shape[1]-1
    a,b,c=[y[i,j+h] for h in (-1,0,1)]
    f=grid[i,j]+.05*(a-c)/(a-2*b+c)
    return float(1200*np.log2(f[1]/f[0]))
def test(d):
    rows=[]
    for main,end in [(10,10),(20,10),(25,25),(30,20),(30,30),(35,30)]:
        set_temp(main)
        grid=np.array([466,582.5])[:,None]+np.arange(-45,45.01,.1)
        m=C.E.Model(grid.ravel())
        p=np.array(d['main']);t=np.array(list(d['termination'].values()))
        bore=C.B.matrix(m,p,n=160)
        set_temp(end)
        T,a=C.term_chain(m.w,t)
        z,_=air.zin_and_uout(air.mm(bore,T),air.z_rad(m.w,a))
        if main==end:assert np.allclose(z,C.evaluate(m,p,t,n=160)[0])
        rows.append([main,end,interval(m.zt,grid),interval(z,grid)])
    return rows
if __name__=='__main__':
    try:
        models=dict(f=base)
        for path in sys.argv[1:]:
            models[Path(path).stem]=json.loads(Path(path).read_text())
        print(json.dumps({k:test(v) for k,v in models.items()}))
    finally:
        air.C,air.RHO,air.ETA=original
