"""Compensate a local bore change using linearized complex impedance near G4."""
from dual_attack import gs,trial
from cg_search import *
import opt_c08_lowres as C
from scipy.optimize import lsq_linear
def shapes():
    src=designs()['S0']
    C.CH_R1,C.CH_R2=src['chamber_r_mm']
    p=np.array(src['main']);t=np.array(list(src['termination'].values()))
    m=C.E.Model(np.r_[np.arange(325,391,2),np.arange(220,251,2)])
    def ev(x):return C.evaluate(m,x,t,n=160)[0]
    z=ev(p)
    J=np.array([(ev(p+.001*b)-z)/.001/(abs(z)+1e5) for b in np.eye(len(p))[:14]]).T
    ds={}
    for j,(idx,d) in enumerate([(4,-.12),(4,-.18),(2,.14),(11,-.14),(12,-.15),(1,.13)]):
        for h,w in enumerate((0,.25,1)):
            a=copy.deepcopy(src)
            mat=J*np.where(m.f>300,1,w)[:,None]
            mat=np.vstack([mat.real,mat.imag,.15*np.eye(14)])
            mask=np.arange(14)!=idx
            delta=np.zeros(14);delta[idx]=d
            delta[mask]=lsq_linear(mat[:,mask],-mat[:,idx]*d,bounds=(-.12,.12)).x
            a['main'][:14]=(p[:14]+delta).tolist()
            ds[f'G{j}{h}']=a
    return ds
def test(item):
    n,d=item
    k,z=prep(item);F.L._Z[k]=z
    scores=[]
    for key,v in gs:
        f=trial((n,*key))[0]
        scores.append(int(f>0 and abs(1200*np.log2(f/v[0]))<=10))
    a=None
    if sum(scores)==len(gs)==22:
        a=measure((n,4000,True))
    print(n,sum(scores),a,file=sys.stderr,flush=True)
    return n,dict(g=scores,glide=a)
if __name__=='__main__':
    ds=shapes()
    with F.Pool(7) as pool:print(json.dumps(dict(pool.map(test,ds.items(),chunksize=1)),default=float))
