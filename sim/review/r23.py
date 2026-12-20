from r22 import *
def fit23(damp):
    m=variant(1)
    g=(np.array([233,350,466,582,699,805,908,1005])[:,None]+np.arange(-12,13,6)).ravel()
    h=g.copy();h[15:20]+=5
    target=response(h,m)[0]
    target[5:10]=response(g[5:10],base19)[0]
    target[-5:]*=damp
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
        ms=dict(zip('ABC',pool.map(fit23,[1,.85,.7])))
    (root/'r23.json').write_text(json.dumps(ms))
