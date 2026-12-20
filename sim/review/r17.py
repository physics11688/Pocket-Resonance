from r16e_compare import *
def retune(m,shift,gain):
    g=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    h=g.copy()
    h[20:30]+=shift
    target=response(h,m)[0]
    target[20:30]*=gain
    v0=np.array(m['main'][:14])
    v=v0.copy()
    def drag(u):
        r=np.interp(np.arange(240)/240,np.linspace(0,1,16),list(u)+m['main'][14:16])
        return np.mean(r**-4.8)
    def loss(u):
        m['main'][:14]=u.tolist()
        e=response(g,m)[0]/target-1
        return np.r_[e.real,e.imag,20*(drag(u)/drag(v0)-1.)]
    for _ in range(4):
        e=loss(v)
        J=np.stack([(loss(v+u)-loss(v-u))/.02 for u in .01*np.eye(14)],1)
        v+=np.linalg.solve(J.T@J+.12*np.eye(14),-J.T@e-.12*(v-v0))
        v=np.clip(v,v0-.4,v0+.4)
    loss(v.round(4))
    return m
from statistics import median
if __name__=='__main__':
    data=json.loads((root/'r16_validation.json').read_text())
    out={}
    for n,(s,gain) in zip('ABCD',[(0,1.2),(4,1.1),(-4,1.1),(0,.85)]):
        m=retune(copy.deepcopy(models['R16E']),s,gain)
        init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(job,[(n,*k) for k in data['keys']])
        out[n]=dict(model=m,rows=rows)
        print(n,run(m,0,30681)['max_ratio'],flush=True)
        for i in range(2,9):
            pairs=list(zip(data['R16E'],rows))[6*(i-2):6*(i-1)]
            d=[y[1]-x[1] for x,y in pairs if None not in x+y and max(abs(x[0]),abs(y[0]))<=100]
            print(i,sum(y[0]!=None and abs(y[0])<=30 for _,y in pairs),len(d),median(d) if d else None,flush=True)
    (root/'r17.json').write_text(json.dumps(out,allow_nan=False))
