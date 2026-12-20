"""R10F retune with same two closed stubs. Linux fork."""
from r10_check import *
flow=json.loads((root/'r10_flow.json').read_text())
key=flow['key']
def fit():
    f=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    z=L.impedance('trumpet',f)
    m.update(copy.deepcopy(flow['model']))
    x0=np.array(m['main'][:14])
    def loss(x):
        m['main'][:14]=x.tolist()
        e=load(split(f,key[0]),*key[1:])[0]/z-1
        return np.r_[e.real,e.imag,20*max(0,pressure(m)-1.03)]
    x=x0.copy()
    for _ in range(5):
        e=loss(x)
        J=np.stack([(loss(x+u)-loss(x-u))/.02 for u in np.eye(14)*.01],1)
        x+=np.linalg.solve(J.T@J+.045*np.eye(14),-J.T@e-.045*(x-x0))
        x=np.clip(x,np.maximum(4.5,x0-.45),np.minimum(10,x0+.45))
    loss(x.round(4))
if __name__=='__main__':
    fit()
    init(key)
    with F.Pool(7) as pool:
        rows=pool.map(trial,[('dual',*k) for k in base9['keys']+base9['sweeps']],chunksize=1)
    f=F.LP.freqs()
    g=load(split(f,key[0]),*key[1:])[1]
    loud=max(max(F.LP.rel_dBA(f,g,C.E.Model(f).gt,pm=p)) for p in (3000.,5000.))
    rng=np.random.default_rng(153)
    dc=[pressure(F.perturb(m,rng)) for _ in range(500)]
    print(pressure(m),max(dc),sum(v>1.05 for v in dc),loud,flush=True)
    (root/'r11_fit.json').write_text(json.dumps(dict(key=key,model=m,tests=dc,dc=pressure(m),loud=float(loud),rows=rows),allow_nan=False))
