"""Known switch time, equal-power crossfade. Tests detectors, not brass acoustics."""
from low_glide import *
from period_glide import periodic
t=np.arange(round(1.2*fs))/fs
for a,b in [(349.5,233.),(233.,349.5)]:
    z=np.clip((t-.55)/.10,0,1)*np.pi/2
    for harmonic in (0,.6,1.2):
        def tone(f):
            return np.sin(2*np.pi*f*t)+harmonic*np.sin(4*np.pi*f*t)
        p=1000*(np.cos(z)*tone(a)+np.sin(z)*tone(b))
        results=[]
        for ms,spec in [(10,False),(20,False),(30,False),(30,True),(0,False)]:
            tr=track(p,t,ms,spec) if ms else periodic(p,t)
            hit=np.abs(tr[:,1]/b-1)<.02
            good=np.flatnonzero(np.convolve(hit.astype(int),np.ones(10),'valid')==10)
            results.append(round(1000*(tr[good[0],0]-.6)) if len(good) else None)
        print(a,b,harmonic,results)
