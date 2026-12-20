from r10_check import *
if __name__=='__main__':
    key=json.loads((root/'r10_check.json').read_text())['key']
    data={}
    for delta in (.25,.5,.75,1.0):
        a=copy.deepcopy(m)
        a['termination']['bleed_d_mm']+=delta
        rng=np.random.default_rng(7)
        vals=[pressure(F.perturb(a,rng)) for _ in range(100)]
        data[str(delta)]=vals
        print(delta,max(vals),sum(v>1.05 for v in vals),flush=True)
        if max(vals)<=1.05:break
    m.update(a)
    init(key)
    with F.Pool(7) as pool:
        rows=pool.map(trial,[('dual',*k) for k in base9['keys']+base9['sweeps']],chunksize=1)
    f=F.LP.freqs()
    g=load(split(f,key[0]),*key[1:])[1]
    loud=max(max(F.LP.rel_dBA(f,g,C.E.Model(f).gt,pm=p)) for p in (3000.,5000.))
    print(pressure(m),loud,flush=True)
    (root/'r10_flow.json').write_text(json.dumps(dict(key=key,model=m,tests=data,dc=pressure(m),loud=float(loud),rows=rows),allow_nan=False))
