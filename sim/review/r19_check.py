from r19 import *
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
    hz0,rms,_=L.analyse(x,p)
    return [j*10+30 if len(obs)-j>=11 else None,round(float(1200*np.log2(hz0/(116.5*i))),2) if hz0 and rms>=50 else None]
candidates={'R16E':None,'R19A':(10,1.6,88),'R19B':(120,1.6,88)}
if __name__=='__main__':
    keys=[(i,p,r) for i in (2,3,5,6,7,8) for p in (2050,3150) for r in (.775,.815,.855)]
    out=dict(keys=keys)
    for n,k in candidates.items():
        L._Z[n]=impulse19(k)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(slot,[(n,*q) for q in keys],chunksize=1)
            hold=[drift(v['hz']) for v in pool.map(loop,[(n,3,p,r,1) for p in (2250,3500) for r in (.75,.77)])]
        out[n]=dict(key=k,rows=rows,hold=hold)
        print(n,hold,flush=True)
        for j in range(0,len(rows),6):
            b=rows[j:j+6]
            print(keys[j][0],sum(c!=None and abs(c)<=30 for t,c in b),[t for t,c in b],flush=True)
        (root/'r19_check.json').write_text(json.dumps(out))
