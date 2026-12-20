from r22 import *
def fit24(params):
    m=json.loads((root/"r23d.json").read_text())["D"]
    d4,d6,d8,gain=params
    g=(np.array([233,350,466,582,699,908,1005])[:,None]+np.arange(-12,13,6)).ravel()
    h=g.copy();h[10:15]+=d4;h[20:25]+=d6;h[25:30]+=d8
    target=response(h,m)[0]
    target[10:15]*=gain
    target[25:30]*=1.10
    v0=np.array(m['main'][:14]);v=v0.copy()
    def err(u):
        m['main'][:14]=u.tolist()
        e=response(g,m)[0]/target-1
        e[15:20]*=1.7
        return np.r_[e.real,e.imag,15*(np.mean(u**-4.8)/np.mean(v0**-4.8)-1)]
    for _ in range(4):
        e=err(v)
        J=np.stack([(err(v+u)-err(v-u))/.02 for u in .01*np.eye(14)],1)
        v+=np.linalg.solve(J.T@J+.12*np.eye(14),-J.T@e-.12*(v-v0))
        v=np.clip(v,v0-.35,v0+.35)
    err(v.round(4))
    return m
if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        ms=dict(zip("ABC",pool.map(fit24,[(3,6,8,1.12),(1,4,5,1.18),(4,7,11,1.05)])))
    (root/'r24.json').write_text(json.dumps(ms))
