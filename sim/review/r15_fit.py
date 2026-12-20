from r14_acoustic import *
from r13_margin import run
base=json.loads((root/'r14_plus.json').read_text())['geometry']
c20=json.loads((root.parent/'results/c20.json').read_text())
grid=np.fft.rfftfreq(L.NFFT,1/L.FS);grid[0]=.5
f=LP.freqs()
T,z,_=A.trumpet(2*np.pi*f)
x,y=A.zin_and_uout(T,z)
def init(n,m):
    L._Z[n]=np.fft.irfft(response(grid,m)[0],L.NFFT)[:L.NFFT//2]
def fit(k):
    a=copy.deepcopy(base)
    h=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    g=h.copy();g[5:10]+=k
    target=response(g,c20)[0]
    target[5:10]*=1.12
    start=np.array(a['main'][:14])
    def loss(v):
        a['main'][:14]=v.tolist()
        e=response(h,a)[0]/target-1
        return np.r_[e.real,e.imag]
    v=start.copy()
    for _ in range(5):
        e=loss(v)
        J=np.stack([(loss(v+u)-loss(v-u))/.02 for u in .01*np.eye(14)],1)
        v+=np.linalg.solve(J.T@J+.1*np.eye(14),-J.T@e-.1*(v-start))
        v=np.clip(v,start-.48,start+.48)
    loss(v.round(4))
    init('fit',a)
    traces=[loop(('fit',3,2450,r,1))['hz'] for r in (.75,.77)]
    return dict(model=a,sweeps=traces,loud=float(max(LP.rel_dBA(f,response(f,a)[1],abs(x*y)))),dc=run(a,0,101))
def drift(h):
    return max(abs(1200*np.log2(v/h[0])) for v in h[:3]) if all(h[:3]) else 999
if __name__=='__main__':
    with get_context('fork').Pool(5) as pool: rows=pool.map(fit,[0,2,4,6,8])
    for r in rows:print([round(drift(h),1) for h in r['sweeps']],r['loud'],r['dc']['max_ratio'])
    (root/'r15_fit.json').write_text(json.dumps(rows,allow_nan=False))
