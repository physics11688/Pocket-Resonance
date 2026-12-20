from r20c_check import *
def noise(pair):
    m,key=pair
    return float(max(LP.rel_dBA(f,multi(f,m,key)[1],abs(x*y))))
if __name__=='__main__':
    out={}
    for n,key in candidates.items():
        model=base19
        rng=np.random.default_rng(20181)
        ms=[]
        for i in range(64):
            m=copy.deepcopy(model)
            off=rng.uniform(-.1,.1)
            p=m['main']
            p[:-1]=(np.array(p[:-1])+(off+rng.normal(0,.05,len(p)-1))/2).tolist()
            t=m['termination']
            for k in t:
                if k.endswith('_d_mm'):t[k]+=off+rng.normal(0,.05)
                elif k.endswith('_L_mm'):t[k]+=rng.normal(0,.5)
                elif k.endswith('_cc'):t[k]*=1+rng.normal(0,.01)
            ms.append((m,[(i,d+off+rng.normal(0,.05),l+rng.normal(0,.5)) for i,d,l in key]))
        with get_context('fork').Pool(4) as pool:out[n]=pool.map(noise,ms)
        dc=run(model,0,20181)
        print(n,dc,flush=True)
        print(n,max(out[n]),sum(v>-35 for v in out[n]),flush=True)
    (root/'r20c_noise.json').write_text(json.dumps(out))
