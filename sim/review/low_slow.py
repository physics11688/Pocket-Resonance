"""Check whether the weak C4 miss is a late start. No model changes."""
from low_pair import *
def test(name):
    p,_=F.L.simulate(name,231.5*.68,2250,T=1.2)
    out=[]
    for t in (.45,.6,.75,.9,1.05,1.2):
        f,rms,_=F.L.analyse(p[:round(t*F.L.FS)],2250)
        out.append([t,float(f),float(rms)])
    return name,out
if __name__=='__main__':
    ds=candidates()
    with F.Pool(6) as pool:
        F.L._Z.update(dict(pool.map(prep,[(k,ds[k]) for k in sys.argv[1:]])))
    with F.Pool(6) as pool:print(json.dumps(dict(pool.map(test,['trumpet',*sys.argv[1:]]))))
