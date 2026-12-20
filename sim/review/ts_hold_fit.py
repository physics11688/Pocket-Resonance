from ts_hold import *
def fit(item):
    top,w=item
    n=f'R{top}_{w}'
    f=(116.5*np.arange(2,top+1)[:,None]+np.arange(-12,13,6)).ravel()
    weight=np.where(f<720,1.,w)
    target=L.impedance('trumpet',f)
    x0=np.array(ts['main'][:14])
    def model(x):return dict(ts,main=x.tolist()+ts['main'][14:])
    def loss(x):
        e=weight*(F.EV.z_of(F._file(model(x),n),f)/target-1)
        return np.r_[e.real,e.imag]
    x=x0.copy()
    for _ in range(4):
        J=np.stack([(loss(x+u)-loss(x-u))/.02 for u in .01*np.eye(14)],1)
        x+=np.linalg.solve(J.T@J+.12*np.eye(14),-J.T@loss(x)-.12*(x-x0))
        x=np.clip(x,np.maximum(4.5,x0-.6),np.minimum(10,x0+.6))
    return n,scan((n,model(x.round(4))))
if __name__=='__main__':
    with F.Pool(6) as pool:
        data=dict(pool.map(fit,[(top,w) for top in (8,10,13) for w in (.4,1)]))
    for n,row in data.items():print(n,row['worst'],row['err'],flush=True)
    (root/'ts_hold_fit.json').write_text(json.dumps(data,allow_nan=False))
