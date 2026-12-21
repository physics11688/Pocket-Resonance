"""Descending-pressure proxy. Require actual plateau sound before estimating loss."""
from r30_doc import *
from r31 import release
from r31_fit import fit
def settings(c):
    anchors=[2,4,6]
    values=np.array([fit(i,c) for i in anchors])
    assert max(values[:,2])<1e-5
    return [(116.5*i*2**(c/1200)*np.interp(i,anchors,values[:,0]),np.interp(i,anchors,values[:,1]),.001*np.interp(i,anchors,np.array(gap)[::2])) for i in range(2,7)]
def probe(k):
    n,i,Q,seconds=k
    j=i-2
    f,mass,h0=params[Q][j] if Q else (fl[j],9,gap[j]*.001)
    lip=dict(Ql=20,b=.012,h0=h0,mu300=mass*f/300)
    pm=9*116.5*i
    wave=release(n,f,pm,lip,seconds)[0]
    assert np.isfinite(wave).all()
    N=10*seconds
    frames=wave.reshape(20+N,-1)
    rms=frames.std(axis=1)
    sp=abs(np.fft.rfft((frames-frames.mean(axis=1,keepdims=True))*np.hanning(4410),n=44100))
    cents=1200*np.log2((100+sp[:,100:1500].argmax(axis=1))/(116.5*i))
    def limit(th):
        ok=(rms>=th)&(abs(cents)<=100)
        if not ok[17:20].all():return None
        miss=np.flatnonzero(~ok[20:])
        return round(pm*(1-miss[0]/N)) if len(miss) else 0
    return [limit(50),limit(100),round(float(np.median(cents[17:20])),1)]
def run31(jobs,file):
    L.impulse('trumpet')
    with get_context('fork').Pool(6) as pool:
        out=list(zip(jobs,pool.map(probe,jobs,chunksize=1)))
    print(out,flush=True)
    (root/file).write_text(json.dumps(out))
if __name__=='__main__':
    params={c:settings(c) for c in (20,30)}
    run31([('trumpet',i,c,6) for c in (0,20,30) for i in range(2,7)],'r31_test.json')
