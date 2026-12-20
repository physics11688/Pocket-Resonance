"""C-E transfer, same controls. Pressure at cup, not force on lip tissue."""
from phrase_probe import *
from joint_fit import base
import tempfile
def analyze(job):
    n,r,pm,ms=job
    data=phrase((n,r,pm,ms,[4,5]),trace=True)
    if not data:return None
    p,u,(s,end)=data
    fs=L.FS
    # 40 ms Hann frames, 5 ms nominal hops. Strongest AC component.
    times=np.arange(-50,ms+301,5)
    centers=s+np.rint(times*fs/1000).astype(int)
    m=round(.02*fs)
    frames=p[centers[:,None]+np.arange(-m,m)]
    ac=frames-frames.mean(1,keepdims=True)
    y=abs(np.fft.rfft(ac*np.hanning(2*m),8192))
    f=np.fft.rfftfreq(8192,1/fs)
    peak=f[1+np.argmax(y[:,1:],axis=1)]
    loud=ac.std(1)>=.02*pm
    def target(i):return loud & (abs(1200*np.log2(peak/(116.5*i)))<=50)
    valid=target(4)[times<=-20].all()
    hit=target(5)
    settled=np.flatnonzero(np.logical_and.accumulate(hit[::-1])[::-1] & (times>=0) & (times<=ms+240))
    t=int(times[settled[0]]) if valid and len(settled) else None
    # Last 150 ms, through-flow and local plane-wave approximation
    a=p[-6615:];b=u[-6615:]
    z=A.A.RHO*A.A.C/(np.pi*A.A.MP_SPEC['cup_r']**2)
    return dict(start=bool(valid),settle_ms=t,weak_frames=int(sum(~loud[times>=0])),
                rms_Pa=float(a.std()),return_Pa=float(((a-z*b)/2).std()),flow_Lps=float(b.mean()*1000),
                min_transition_Pa=float(min(ac.std(1)[times>=0])))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'f.json';fn.write_text(json.dumps(base))
        names=A.P.prepare([str(fn)]+[str(root/(n+'.json')) for n in sys.argv[1:] if n!="--forte"])
        keys=[(r,p,t) for p in (2000,2250,4000) for r in (.74,.75,.76,.78,.79) for t in (40,120)]
        if "--forte" in sys.argv:keys=[((a,b),4000,t) for a in (.65,.68,.71,.74,.77,.80) for b in (.68,.72,.76,.80,.84) for t in (40,120)]
        out=dict(keys=keys)
        with get_context('fork').Pool(7) as pool:
            for n in names:
                jobs=[(n,*k) for i,k in enumerate(keys) if n=="trumpet" or (out["trumpet"][i] and out["trumpet"][i]["settle_ms"] is not None)]
                values=iter(pool.map(analyze,jobs))
                out[Path(n).name]=[next(values) if n=="trumpet" or (out["trumpet"][i] and out["trumpet"][i]["settle_ms"] is not None) else "excluded" for i in range(len(keys))]
                print(Path(n).name,file=sys.stderr,flush=True)
        print(json.dumps(out,allow_nan=False))
