from r10_check import *
for change in (0,.5):
    a=copy.deepcopy(m)
    a['termination']['bleed_d_mm']+=change
    rng=np.random.default_rng(81)
    v=np.array([pressure(F.perturb(a,rng)) for _ in range(500)])
    print(change,np.sum(v>1.05),np.percentile(v,[50,95,100]))
