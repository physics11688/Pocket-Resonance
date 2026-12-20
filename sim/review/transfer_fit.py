"""Fit the reference complex input load before testing matched starts. Linux fork."""
from low_pair import F,root,json,prep,np
from g_feedback import loop
import opt_c08_lowres as C
L=F.L
base=json.loads((root/'DA23.json').read_text())
gb=json.loads((root/'g_screen.json').read_text())['models']['GB3']
freq=(116.5*np.arange(2,7)[:,None]+np.array([-12,-6,0,6,12])).ravel()
ref=L.impedance('trumpet',freq)
def shape(x):
    return dict(base,main=x.tolist()+base['main'][14:])
def ratio(a,f=freq):
    return F.EV.z_of(F._file(a,'transfer_fit'),f)/L.impedance('trumpet',f)
def loss(x):
    e=ratio(shape(x))-1
    return np.r_[e.real,e.imag]
def fit():
    x0=np.array(base['main'][:14])
    x=x0.copy()
    for _ in range(4):
        e=loss(x)
        J=np.stack([(loss(x+u)-e)/.015 for u in .015*np.eye(len(x))],1)
        dx=np.linalg.solve(J.T@J+.24*np.eye(len(x)),-J.T@e-.24*(x-x0))
        x=np.clip(x+dx,np.maximum(x0-.5,4.5),np.minimum(x0+.5,10))
        print('fit',np.linalg.norm(loss(x)),flush=True)
    return shape(x.round(4))
def start(job):
    n,i,pm,r=job
    p,_=L.simulate(n,116.5*i*r,pm,T=.8)
    f,rms,_=L.analyse(p,pm)
    if not f or rms<50:return [None,None,float(rms)]
    x=p[-6615:]
    s=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),131072))
    df=L.FS/131072
    j=np.argmax(s*(abs(np.arange(len(s))*df-f)<6))
    a,b,c=np.log(s[j-1:j+2]+1e-15)
    hz=(j+.5*(a-c)/(a-2*b+c))*df
    amp=p.reshape(-1,441).std(axis=1)
    hits=np.flatnonzero(np.convolve((amp>=.9*rms).astype(int),np.ones(3),'valid')==3)
    return [float(1200*np.log2(hz/(116.5*i))),int(hits[0]*10) if hits.size else None,float(rms)]
if __name__=='__main__':
    ds={'DA23':base,'GB3':gb,'TF1':fit()}
    keys=[(i,pm,r) for i in range(2,7) for pm in (1750,2750,3250) for r in (.73,.77,.79,.83)]
    data=dict(keys=keys,TF1=ds['TF1'],starts={},loads={},sweeps={})
    for n,a in ds.items():
        z=ratio(a)
        data['loads'][n]=dict(mag=abs(z).tolist(),phase=np.angle(z,deg=True).tolist(),
            error=float(np.sqrt(np.mean(abs(z-1)**2))),Pa=[float(C.dc(np.array(a['main']),np.array(list(a['termination'].values())),q)) for q in (.0001,.0002,.0003)])
    with F.Pool(3) as pool:L._Z.update(dict(pool.map(prep,ds.items())))
    with F.Pool(7) as pool:
        for n in ('trumpet',*ds):
            data['starts'][n]=pool.map(start,[(n,*k) for k in keys],chunksize=1)
            print(n,flush=True)
        data['sweep_keys']=json.loads((root/'g_feedback.json').read_text())['keys']
        data['sweeps']['TF1']=pool.map(loop,[('TF1',*k) for k in data['sweep_keys']],chunksize=1)
    (root/'transfer_fit.json').write_text(json.dumps(data,allow_nan=False))
