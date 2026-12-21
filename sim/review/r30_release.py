"""Descending-pressure proxy. Require actual plateau sound before estimating loss."""
from r30_doc import *
def release(name,fl,pm,LIP):
    FS,RHO,impulse=L.FS,L.RHO,L.impulse
    T,ramp=4.,.02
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
        pmi = pm * min(1., i / nr, (n-i) / (2*FS))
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
    n,j,mode=k
    freq=fl[j] if mode=='doc' else 116.5*(2+j)*.811
    lip=dict(Ql=20.,b=.012,h0=gap[j]*.001,mu300=9*freq/300) if mode=='doc' else default
    pm=minimum[j]*1.5
    wave=release(n,freq,pm,lip)[0]
    rows=[]
    for x in wave.reshape(40,-1):
        a=abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),44100))
        f=100+a[100:1500].argmax()
        rows.append([int(f),round(float(x.std()),2)])
    def loss(th):
        ok=[r>=th and abs(1200*np.log2(f/(116.5*(j+2))))<=100 for f,r in rows]
        if not all(ok[17:20]):return None
        for i in range(20,40):
            if not ok[i]:return round(pm*(40-i)/20)
        return 0
    return [loss(50),loss(100),rows]
if __name__=='__main__':
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,j,m) for n in ('trumpet','F') for m in ('legacy','doc') for j in range(5)]
    with get_context('fork').Pool(6) as pool:out=list(zip(jobs,pool.map(probe,jobs)))
    print([(k,v[:2]) for k,v in out])
    (root/'r30_release.json').write_text(json.dumps(out))
