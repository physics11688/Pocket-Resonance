"""Stationary 1 kPa sinusoid; report correctly detected frames, not a player model."""
from low_glide import *
t=np.arange(fs)/fs
for freq in [233.,349.5,466.,582.5]:
    for ms in (10,20,30):
        rates=[]
        for phase in np.arange(8)*np.pi/4:
            tr=track(1000*np.sin(2*np.pi*freq*t+phase),t,ms)
            hit=np.abs(tr[:,1]/freq-1)<.01
            rates.append(hit.mean())
            if ms>=20:assert hit.all()
            if freq==233 and ms==10:assert not np.convolve(hit.astype(int),np.ones(10),'valid').max()==10
        print(freq,ms,round(100*np.mean(rates),1))
