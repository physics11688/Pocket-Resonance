from r15_fit import *
def noise(m):
    return float(max(LP.rel_dBA(f,response(f,m)[1],abs(x*y))))
if __name__=='__main__':
    a=json.loads((root/'r15_fit.json').read_text())[4]['model']
    a["termination"]["outlet_L_mm"]+=8
    out={}
    for n,model in [('R15B',a)]:
        rng=np.random.default_rng(18193)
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
            ms.append(m)
        with get_context('fork').Pool(4) as pool:out[n]=pool.map(noise,ms)
        print(n,max(out[n]),sum(v>-35 for v in out[n]),flush=True)
    (root/'r15b_extra.json').write_text(json.dumps(out))
