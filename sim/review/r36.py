from r31_test import *
def play(name,src,dst,ms,lag,freeze,offset):
    FS,RHO=L.FS,L.RHO
    z=L.impulse(name)
    K=len(z)
    z0=z[0]
    zr=z[1:][::-1].copy()
    n=4*FS+offset
    U=np.zeros(n+K)
    p=np.empty(n)
    a=np.clip((np.arange(n)-offset-2*FS)/round(ms*FS/1000),0,1)
    f,m,g=((1-a)*v+a*w for v,w in zip(par[src-2],par[dst-2]))
    if freeze: m[:]=m[0]
    bcurve=np.clip((np.arange(n)-offset-2*FS-round(lag*FS/1000))/round(ms*FS/1000),0,1)
    pm=9*116.5*(src+(dst-src)*bcurve)*np.minimum(1,np.arange(n)/882)
    Ql,b=20.,.012
    h,v=g[0],0.
    dt=1/FS
    sq=np.sqrt(2/RHO)
    for i in range(n):
        wl,mu,h0,pmi=2*np.pi*f[i],m[i],g[i],pm[i]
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
    return p[offset:]
def longest(mask):
    d=np.diff(np.r_[0,mask,0])
    return int(max(np.where(d==-1)[0]-np.where(d==1)[0],default=0)*10)
def trial(k):
    n,s,t,ms,lag,freeze,offset=k
    p=play(*k)
    assert np.isfinite(p).all()
    w=np.lib.stride_tricks.sliding_window_view(p,1764)[::441]
    sp=abs(np.fft.rfft((w-w.mean(1,keepdims=True))*np.hanning(1764),8192))
    j=19+sp[:,19:279].argmax(1)
    a,b,c=np.log(np.maximum(sp[np.arange(len(j))[:,None],j[:,None]+[-1,0,1]],1e-15)).T
    f=(j+.5*(a-c)/np.minimum(a-2*b+c,-1e-12))*44100/8192
    rms=w.std(1)
    times=np.arange(len(w))*10-1980
    def err(i):return 1200*np.log2(f/(116.5*i))
    pre=(times>=-300)&(times<=-20)
    initial=bool(((abs(err(s))<=80)&(rms>=100))[pre].all())
    post=times>=0
    def settled(tol):
        good=((abs(err(t))<=tol)&(rms>=100))[post]
        count=int(np.cumprod(good[::-1]).sum())
        return 10*(len(good)-count) if initial and count>=31 else None
    other=(np.minimum(abs(err(s)),abs(err(t)))>80)&(rms>=100)
    return [initial,settled(80),settled(30),longest((rms<100)[post]),longest(other[post]),round(float(np.median(err(t)[-30:])),1) if min(rms[-30:])>=100 else None]
def execute(designs,offsets,file,lag=0,freeze=False):
    global par
    par=settings(20)
    for n,m in designs.items():
        if m:init(n,m)
        else:L.impulse(n)
    jobs=[(n,5,4,50,lag,freeze,o) for n in designs for o in offsets]
    with get_context('fork').Pool(7) as pool:
        out=list(zip(jobs,pool.map(trial,jobs,chunksize=1)))
    (root/file).write_text(json.dumps(out))
    for n in designs:
        print(n,[v[3] for k,v in out if k[0]==n],[v[2] for k,v in out if k[0]==n])
if __name__=='__main__':
    execute({'trumpet':None,'F':modelsF['F']},[round(i*44100/582.5/12) for i in range(12)],'r36.json')
