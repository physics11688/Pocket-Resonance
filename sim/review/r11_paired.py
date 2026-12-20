from r10_check import *
for fn in ('r10_flow','r11_fit','r11b_fit'):
    a=json.loads((root/(fn+'.json')).read_text())['model']
    rng=np.random.default_rng(1043)
    v=np.array([pressure(F.perturb(a,rng)) for _ in range(500)])
    print(fn,np.sum(v>1.05),np.percentile(v,[50,95,100]))
