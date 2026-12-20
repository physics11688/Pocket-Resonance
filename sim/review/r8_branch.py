"""Move the existing closed stub along the 160-section bore. Linux fork."""
from ts_hold import *
from transfer_fit import C
A=C.A
models={'R8':json.loads((root/'ts_hold_fit.json').read_text())['R8_0.4']['model'],'TF1':tf}
def response(key,f):
    tag,pos,d=key
    m=models[tag]
    p=m['main']
    t=list(m['termination'].values())
    w=2*np.pi*f
    saved=C.CH_R1,C.CH_R2
    C.CH_R1,C.CH_R2=m['chamber_r_mm']
    try:T,a=C.term_chain(w,t[:8])
    finally:C.CH_R1,C.CH_R2=saved
    radii=np.interp((np.arange(160)+.5)/160,np.linspace(0,1,len(p)-1),p[:-1])*.001
    pipes=[A.cyl(w,r,p[-1]/160) for r in radii]
    pipes.insert(pos,C.absorber(w,d,t[9]))
    chain=A.chain([A.mouthpiece(w),A.cone(w,.0044,radii[0],.01,n=5)]+pipes+[T])
    z,u=A.zin_and_uout(chain,A.z_rad(w,a))
    return z,abs(u*z)
def score(key):
    f=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    error=abs(response(key,f)[0]/L.impedance('trumpet',f)-1).reshape(7,5)
    return [key,*np.sqrt(np.mean(error**2,axis=1)).tolist()]
def prepare(key):
    f=np.fft.rfftfreq(L.NFFT,1/L.FS);f[0]=.5
    L._Z['branch']=np.fft.irfft(response(key,f)[0],L.NFFT)[:L.NFFT//2]
def screen(row):
    key=row[0]
    prepare(key)
    traces=[trial(('branch',v,3,2500,r,1)) for v in ('base','narrow') for r in (.77,.78)]
    return dict(key=key,drift=list(map(drift,traces)),errors=row[1:])
if __name__=='__main__':
    for n,m in models.items():
        z=response((n,160,m['termination']['absorber_d_mm']),freq)[0]
        assert np.allclose(z,F.EV.z_of(F._file(m,n),freq),rtol=1e-7)
    with F.Pool(7) as pool:
        rows=pool.map(score,[(n,p,d) for n in models for p in range(8,161,8) for d in (1.4,2.2,3.,4.)])
        pick=[]
        for n in models:
            group=[r for r in rows if r[0][0]==n]
            pick.append(score((n,160,models[n]['termination']['absorber_d_mm'])))
            for j in (1,2,3,4):
                pick.append(min((r for r in group if (j-1)*40<r[0][1]<=j*40),key=lambda r:np.linalg.norm(r[1:])))
        out=pool.map(screen,pick,chunksize=1)
    (root/'r8_branch.json').write_text(json.dumps(dict(grid=rows,selected=out),allow_nan=False))
    for r in out:print(r['key'],np.round(r['drift'],1),round(np.linalg.norm(r['errors']),2))
