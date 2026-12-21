from r31_test import *
def play(name,fl,pm,LIP,shifts,block):
    FS,RHO,impulse=L.FS,L.RHO,L.impulse
    ramp=.02
    z = impulse(name)
    K = len(z)
    z0 = z[0]
    zr = z[1:][::-1].copy()                      # for dot with U history
    prefix=2*FS
    n=prefix+block*len(shifts)
    trajectory=np.zeros(n)
    for j,shift in enumerate(shifts):
        a=prefix+j*block
        trajectory[a:a+2205]=np.linspace(trajectory[a-1],shift,2205)
        trajectory[a+2205:a+block]=shift
    omega=2*np.pi*fl*2**(trajectory/1200)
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
        wl=omega[i]
        pmi=pm*min(1.,i/nr)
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
def measure(x,target):
    w=x.reshape(-1,4410)
    spec=abs(np.fft.rfft((w-w.mean(axis=1,keepdims=True))*np.hanning(4410),44100))
    j=100+spec[:,100:1500].argmax(axis=1)
    a,b,c=np.log(np.maximum(spec[np.arange(len(j))[:,None],j[:,None]+[-1,0,1]],1e-15)).T
    f=j+.5*(a-c)/np.minimum(a-2*b+c,-1e-12)
    return [round(float(1200*np.log2(v/target)),2) if r>=100 else None for v,r in zip(f,w.std(axis=1))]
def trial(job):
    name,i,d,levels,frames,scale=job
    fl,mass,h0=par[i-2]
    target=116.5*i
    lip=dict(mu300=mass*fl/300,h0=h0,b=.012,Ql=20.)
    p=play(name,fl,scale*target,lip,np.array(levels)*d,frames*4410)
    assert np.isfinite(p).all()
    start=measure(p[17*4410:20*4410],target)
    vals=measure(p[20*4410:],target)
    return [start,[vals[j:j+frames] for j in range(0,len(vals),frames)]]
def execute(levels,frames,scale,file):
    global par
    par=settings(20)
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,i,d,levels,frames,scale) for n in ('trumpet','F') for i in range(2,7) for d in (-1,1)]
    with get_context('fork').Pool(7) as pool:out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    (root/file).write_text(json.dumps(out))
if __name__=='__main__':
    execute([25,50,100,150,200,300,400,300,200,150,100,50,25,0],4,9,'r33.json')
