from r19_check import *
def multi(f,m,key=None):
    w=2*np.pi*f
    p=m['main']
    r=np.interp((np.arange(160)+.5)/160,np.linspace(0,1,len(p)-1),p[:-1])*.001
    t=list(m['termination'].values())
    pipes=[A.cyl(w,v,p[-1]/160) for v in r]
    pipes.insert(m.get('stub_section',160),absorber(w,*t[8:]))
    assert m.get("stub_section",160)==160
    for idx,d,length in sorted(key,reverse=True):
        assert 0<idx<160
        pipes.insert(idx,absorber(w,d,length))
    for i,R in enumerate(m['chamber_r_mm']):
        a=R*.001
        pipes.extend([tube(w,*t[i*3:i*3+2]),A.cyl(w,a,t[i*3+2]*1e-6/(np.pi*a*a))])
    a=t[6]*.0008
    T=A.chain([A.mouthpiece(w),A.cone(w,.0044,r[0],.01,n=5)]+pipes+[tube(w,*t[6:8]),A.cyl(w,a,.6*a)])
    z,u=A.zin_and_uout(T,A.z_rad(w,a))
    return z,abs(u*z)
def impulse20(key):
    return np.fft.irfft(multi(grid,base19,key)[0],L.NFFT)[:L.NFFT//2]
def score(k):
    h=np.arange(1100.,3001.,5)
    z=multi(h,base19,k)[0]
    return float(np.std(20*np.log10(abs(z))))
if __name__=='__main__':
    for k in [[],[(10,1.6,88)]]:
        np.testing.assert_allclose(multi(grid[:200],base19,k),response(grid[:200],base19,k[0] if k else None))
    rng=np.random.default_rng(2021)
    keys=[[]]
    for _ in range(180):
        pos=rng.choice(np.arange(10,151,10),4,replace=False)
        keys.append([(int(i),float(rng.choice([1.2,1.4])),l) for i,l in zip(pos,[31,42,56,69])])
    with get_context('fork').Pool(6) as pool:rows=list(zip(pool.map(score,keys),keys))
    print(rows[0],sorted(rows)[:3])
    (root/'r20.json').write_text(json.dumps(rows))
