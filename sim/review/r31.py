"""Descending-pressure proxy. Require actual plateau sound before estimating loss."""
from r30_doc import *
def release(name,fl,pm,LIP,seconds):
    FS,RHO,impulse=L.FS,L.RHO,L.impulse
    T,ramp=seconds+2,.02
    z = impulse(name)
    K = len(z)
    z0 = z[0]
    zr = z[1:][::-1].copy()                      # for dot with U history
    n = int(T * FS)
    U = np.zeros(n + K)                          # K leading zeros
    p = np.zeros(n)
    wl = 2 * np.pi * fl
    mu = LIP["mu300"] * 300.0 / fl
    Ql, h0, b = LIP["Ql"], LIP["h0"], LIP["b"]
    dt = 1.0 / FS
    h, v = h0, 0.0
    nr = int(ramp * FS)
    sq = np.sqrt(2 / RHO)
    for i in range(n):
        pmi = pm * min(1., i / nr, (n-i) / (seconds*FS))
        hist = zr[-(K - 1):] @ U[i + 1:i + K]    # sum_{k>=1} z[k] U[i-k]
        k = b * max(h, 0.0) * sq
        D = pmi - hist
        if k == 0.0:
            Ui = 0.0
        elif D >= 0:
            x = (-z0 * k + np.sqrt((z0 * k) ** 2 + 4 * D)) / 2
            Ui = k * x
        else:
            y = (-z0 * k + np.sqrt((z0 * k) ** 2 - 4 * D)) / 2
            Ui = -k * y
        U[i + K] = Ui
        pi = z0 * Ui + hist
        p[i] = pi
        # lip: symplectic Euler
        a = (pmi - pi) / mu - wl / Ql * v - wl * wl * (h - h0)
        v += a * dt
        h += v * dt
    return p, None
def probe(k):
    n,i,Q,seconds=k
    j=i-2
    f=fl[j]
    lip=dict(Ql=Q,b=.012,h0=gap[j]*.001,mu300=9*f/300)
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
    run31([('trumpet',i,q,s) for i in (2,4,6) for q,s in [(20,2),(20,6),(20,12),(16,6),(12,6),(9,6)]],'r31.json')
