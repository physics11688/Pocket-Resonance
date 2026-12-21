from r43 import *
def audit(m):
    h=np.arange(60,1700,.25)
    z=response(h,m)[0]
    ref=L.impedance('trumpet',h)
    return (1200*np.log2(peak(h,z)/peak(h,ref))).tolist()
if __name__=='__main__':
    rng=np.random.default_rng(43992)
    b=json.loads((root/'r43b.json').read_text())
    ms=[b]
    for i in range(32):
        m=copy.deepcopy(b)
        off=rng.uniform(-.1,.1)
        p=m['main']
        p[:-1]=(np.array(p[:-1])+(off+rng.normal(0,.05,len(p)-1))/2).tolist()
        t=m['termination']
        for k in t:
            if k.endswith('_d_mm'):t[k]+=off+rng.normal(0,.05)
            elif k.endswith('_L_mm'):t[k]+=rng.normal(0,.5)
            elif k.endswith('_cc'):t[k]*=1+rng.normal(0,.01)
        ms.append(m)
    with get_context('fork').Pool(6) as pool:out=pool.map(audit,ms)
    (root/'r43_tol.json').write_text(json.dumps(out))
    print(out[0],np.max(abs(np.array(out[1:])+2.5),axis=0))
