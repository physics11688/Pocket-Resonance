"""R10F retune with same two closed stubs. Linux fork."""
from r10_check import *
flow=json.loads((root/'r10_flow.json').read_text())
key=flow['key']
def fit():
    a=json.loads((root/'r11_fit.json').read_text())['model']
    m.update(copy.deepcopy(flow['model']))
    x=np.array(m['main'])
    for weight in np.arange(1.,0.,-.05):
        m['main']=(x+weight*(np.array(a['main'])-x)).round(6).tolist()
        if pressure(m)<=1.033:break
    print('weight',weight,flush=True)
if __name__=='__main__':
    fit()
    init(key)
    with F.Pool(7) as pool:
        rows=pool.map(trial,[('dual',*k) for k in base9['keys']+base9['sweeps']],chunksize=1)
    f=F.LP.freqs()
    g=load(split(f,key[0]),*key[1:])[1]
    loud=max(max(F.LP.rel_dBA(f,g,C.E.Model(f).gt,pm=p)) for p in (3000.,5000.))
    rng=np.random.default_rng(511)
    dc=[pressure(F.perturb(m,rng)) for _ in range(500)]
    print(pressure(m),max(dc),sum(v>1.05 for v in dc),loud,flush=True)
    (root/'r11b_fit.json').write_text(json.dumps(dict(key=key,model=m,tests=dc,dc=pressure(m),loud=float(loud),rows=rows),allow_nan=False))
