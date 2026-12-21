from r29 import *
from scipy.signal import fftconvolve
def check(job):
    n,fs=job
    N=16384*fs//44100
    g=np.fft.rfftfreq(N,1/fs);g[0]=.5
    Z=L.impedance('trumpet',g) if n=='trumpet' else response(g,modelsF['F'])[0]
    z=np.fft.irfft(Z,N)[:N//2]
    rows=[]
    for i,p,r in [(3,2275,.811),(8,3625,.869)]:
        a=simulate(z,116.5*i*r,p,fs)
        y,h,j,s,x=a.T
        d=p*np.minimum(1,np.arange(len(y))/round(.02*fs))-y
        np.testing.assert_allclose(y,fftconvolve(j+s,z)[:len(y)],atol=1e-7)
        np.testing.assert_allclose(j,.008*np.maximum(h,0)*np.sign(d)*np.sqrt(2*abs(d)/L.RHO),atol=1e-11)
        np.testing.assert_allclose(s[1:],20e-6*fs*np.diff(x),atol=1e-13)
        tail=y[-round(.15*fs):]
        spec=abs(np.fft.rfft((tail-tail.mean())*np.hanning(len(tail)),fs*2))
        rows.append([i,float(spec[120:3000].argmax()+120)/2,round(float(tail.std()),2)])
    return rows
if __name__=='__main__':
    assert not simulate(np.array([1.,0.]),300,0,T=.05)[:,[0,2,3,4]].any()
    jobs=[(n,fs) for n in ('trumpet','F') for fs in (44100,88200)]
    with get_context('fork').Pool(4) as pool:out=list(zip(jobs,pool.map(check,jobs)))
    print(out)
    (root/'r29_verify.json').write_text(json.dumps(out))
