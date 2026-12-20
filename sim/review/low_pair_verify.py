"""Use the same perturbations as forte_pair.py and Claude for each design."""
from low_pair import *
if __name__=='__main__':
    ds=candidates()
    cases={}
    for k in sys.argv[2:]:
        rng=np.random.default_rng(7)
        for i,w in enumerate([0,-2,4,2.5,2.5,2.5][:int(sys.argv[1])]):
            d=ds[k] if i<3 else F.perturb(ds[k],rng)
            cases[k+'_'+str(i)]=dict(d,_warp_cents=w)
    print(json.dumps(F.feel_many(cases,7),default=float))
