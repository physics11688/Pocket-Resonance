"""Second closed stub on R9. Insert before the original branch. Linux fork."""
from r8_branch import *
base9=json.loads((root/'r8_branch_test.json').read_text())
m=base9['geometry']
models['R9']=m
def split(f,pos):
    p=m['main'];t=list(m['termination'].values());w=2*np.pi*f
    saved=C.CH_R1,C.CH_R2
    C.CH_R1,C.CH_R2=m['chamber_r_mm']
    try:T,a=C.term_chain(w,t[:8])
    finally:C.CH_R1,C.CH_R2=saved
    r=np.interp((np.arange(160)+.5)/160,np.linspace(0,1,len(p)-1),p[:-1])*.001
    pipes=[A.cyl(w,v,p[-1]/160) for v in r]
    pipes.insert(144,C.absorber(w,t[8],t[9]))
    left=A.chain([A.mouthpiece(w),A.cone(w,.0044,r[0],.01,n=5)]+pipes[:pos])
    right=A.chain(pipes[pos:]+[T])
    return w,left,right,A.z_rad(w,a)
def load(parts,d,length):
    w,left,right,rad=parts
    if d:left=A.mm(left,C.absorber(w,d,length))
    z,u=A.zin_and_uout(A.mm(left,right),rad)
    return z,abs(u*z)
def init(key):
    f=np.fft.rfftfreq(L.NFFT,1/L.FS);f[0]=.5
    z=load(split(f,key[0]),*key[1:])[0]
    L._Z['dual']=np.fft.irfft(z,L.NFFT)[:L.NFFT//2]
def test(k):
    init(k)
    starts=[trial(('dual','base',7,p,r,0)) for p,r in [(1750,.81),(3000,.77)]]
    h=trial(('dual','narrow',3,3200,.77,1))
    return [k,starts,drift(h)]
if __name__=='__main__':
    f=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
    ref=L.impedance('trumpet',f)
    rows=[]
    for pos in range(8,144,8):
        parts=split(f,pos)
        assert np.allclose(load(parts,0,0)[0],response(('R9',144,2.2),f)[0],rtol=1e-7)
        group=[]
        for d in (1.4,2,2.8,3.6):
            for l in range(30,271,10):
                e=abs(load(parts,d,l)[0]/ref-1).reshape(7,5)
                v=np.mean(e**2,axis=1)
                group.append((float(v.sum()+8*v[5]+2*v[1]),[pos,d,l]))
        rows.append(min(group))
    print(rows,flush=True)
    with F.Pool(7) as pool:out=pool.map(test,[k for _,k in rows],chunksize=1)
    (root/'r10_screen.json').write_text(json.dumps(out,allow_nan=False))
    for k,s,h in out:print(k,[x[1] for x in s],round(h,1))
