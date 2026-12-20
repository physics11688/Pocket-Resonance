from r22 import *
def trace(k):
    n,i,p,r=k
    wave=L.simulate(n,116.5*i*r,p,T=1.6)[0]
    hz=np.fft.rfftfreq(44100,1/L.FS)
    out=[]
    for w in wave.reshape(16,-1):
        z=abs(np.fft.rfft((w-w.mean())*np.hanning(len(w)),44100))
        out.append(int(hz[100+z[100:1500].argmax()]))
    return out
if __name__=='__main__':
    init('E',base19)
    jobs=[(n,i,p,r) for n in ('trumpet','E') for i in (7,8) for p,r in [(2800,.87),(3400,.86),(3400,.87)]]
    with get_context('fork').Pool(6) as pool:out=list(zip(jobs,pool.map(trace,jobs)))
    for row in out:print(*row)
    (root/'r22_modes.json').write_text(json.dumps(out))
