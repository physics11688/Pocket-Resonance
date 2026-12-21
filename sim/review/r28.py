"""Sensitivity audit, no design fitting. FS tests keep impulse duration fixed."""
from r26 import *
default=L.LIP.copy()
cases={'base':{},'Q4':dict(Ql=4.),'Q6':dict(Ql=6.),'gap':dict(h0=.0002),
       'mass-20':dict(mu300=1.2),'mass+20':dict(mu300=1.8),'half':{},'double':{},'long':{}}
def audit(k):
    n,i,p,r,case=k
    L.LIP={**default,**cases[case]}
    L.FS={'half':22050,'double':88200}.get(case,44100)
    L.NFFT=16384*L.FS//44100*(2 if case=='long' else 1)
    name=n+case
    if name not in L._Z:
        g=np.fft.rfftfreq(L.NFFT,1/L.FS);g[0]=.5
        z=L.impedance('trumpet',g) if n=='T' else response(g,modelsF['F'])[0]
        L._Z[name]=np.fft.irfft(z,L.NFFT)[:L.NFFT//2]
    x,h=L.simulate(name,116.5*i*r,p,T=1.6,record=True)
    w=x[-int(.15*L.FS):];h=h[-len(w):]
    freq,rms,_=L.analyse(x,p)
    if freq and rms>=50:
        a=abs(np.fft.rfft((w-w.mean())*np.hanning(len(w)),len(w)*8))
        j=round(freq*len(w)*8/L.FS)
        u,v,y=np.log(a[j-1:j+2])
        freq=(j+.5*(u-y)/(u-2*v+y))*L.FS/(8*len(w))
        cents=round(float(1200*np.log2(freq/(116.5*i))),2)
    else:cents=None
    return [cents,round(float(rms),1),round(float(h.min()*1000),3),round(float(np.mean(h<0)),3)]
def batch(pair):
    n,c=pair
    L._Z.clear()
    return [audit((n,*k,c)) for k in keys if c not in ('half','double','long') or k in keys[:2]]
keys=[(3,2275,.811),(8,3625,.869),(3,3375,.781),(3,3375,.851),(2,2275,.811),(4,3375,.851),(5,2275,.811),(6,3375,.851)]
if __name__=='__main__':
    tasks=[(n,c) for c in cases for n in ('T','F')]
    out={'keys':keys}
    with get_context('fork').Pool(6) as pool:
        for (n,c),rows in zip(tasks,pool.imap(batch,tasks)):
            out[n+c]=rows
            print(n,c,[v[0] for v in rows],rows[0][2:],flush=True)
    (root/'r28.json').write_text(json.dumps(out))
