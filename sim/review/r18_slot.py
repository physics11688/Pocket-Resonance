from r18 import *
def slot(k):
    n,i,p,r=k
    x=L.simulate(n,116.5*i*r,p,T=1.6)[0]
    win=np.hanning(2646)
    hz=np.fft.rfftfreq(8192,1/L.FS)
    band=np.flatnonzero((hz>100)&(hz<1250))
    obs=[]
    for a in range(0,len(x)-len(win)+1,441):
        w=x[a:a+len(win)]
        sp=abs(np.fft.rfft((w-w.mean())*win,8192))
        peak=hz[band[sp[band].argmax()]]
        obs.append(w.std()>=100 and abs(1200*np.log2(peak/(116.5*i)))<=80)
    # start of final uninterrupted region, at least 100 ms of frame centres
    j=len(obs)-int(np.cumprod(obs[::-1]).sum())
    return j*10+30 if len(obs)-j>=11 else None
if __name__=='__main__':
    keys=json.loads((root/'r18.json').read_text())['keys'][:18]
    for n,m in models.items():init(n,m)
    with get_context('fork').Pool(7) as pool:
        d={n:pool.map(slot,[(n,*k[:3]) for k in keys],chunksize=1) for n in models}
    print(d)
    (root/'r18_slot.json').write_text(json.dumps(d))
