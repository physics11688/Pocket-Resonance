from r31_test import *
def play(name,fl,pm,LIP,initial,seconds):
    FS,RHO,impulse=L.FS,L.RHO,L.impulse
    T,ramp=seconds,.02
    z = impulse(name)
    K = len(z)
    z0 = z[0]
    zr = z[1:][::-1].copy()                      # for dot with U history
    prefix=round(2.2*FS) if initial else 0
    n = prefix+int(T * FS)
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
        if i < prefix:
            a=min(1.,max(0.,(i-2*FS)/(.2*FS)))
            pmi=initial*min(1.,i/nr)*(1-a)+pm*a
        else:
            pmi=pm if prefix else pm*min(1.,i/nr)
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
    return p
def analyze(w,i):
    x=w.reshape(-1,4410)
    spec=abs(np.fft.rfft((x-x.mean(axis=1,keepdims=True))*np.hanning(4410),44100))
    f=100+spec[:,100:1500].argmax(axis=1)
    cents=1200*np.log2(f/(116.5*i))
    rms=x.std(axis=1)
    good=(rms>=100)&(abs(cents)<=100)
    return [bool(good[-3:].all()),round(float(np.median(cents[-3:])),1),
            round(float(rms[-1]),1),round(float(rms[-3]),1),bool(good.all())]
def trial(k):
    n,i,scale,warm,seconds=k
    f,mass,h0=par[i-2]
    lip=dict(Ql=20,b=.012,h0=h0,mu300=mass*f/300)
    p=play(n,f,minimum[i-2]*scale,lip,9*116.5*i if warm else 0,seconds)
    assert np.isfinite(p).all()
    if warm:assert analyze(p[:88200],i)[0]
    tail=p[-44100*seconds:]
    return [analyze(tail[:44100],i),analyze(tail,i)]
def run(keys,file):
    global par
    par=settings(20)
    init('F',modelsF['F'])
    L.impulse('trumpet')
    with get_context('fork').Pool(7) as pool:out=list(zip(keys,pool.map(trial,keys,chunksize=1)))
    (root/file).write_text(json.dumps(out))
    for (k,a),(_,b) in zip(out[::2],out[1::2]):
        print(k[:3],a[0][0],b[0][0],a[1],b[1])
if __name__=='__main__':
    run([(n,i,s,w,3) for n in ('trumpet','F') for i in range(2,7)
         for s in (.8,1.,1.2) for w in (False,True)],'r32.json')
