from r18_growth import *
if __name__=='__main__':
    for N in (16384,32768,65536):
        g=np.fft.rfftfreq(N,1/L.FS);g[0]=.5
        for n,m in models.items():
            z=np.fft.irfft(response(g,m)[0],N)[:N//2]
            print(N,n,[round(float(pole(z,116.5*i*.815,2050,f)[0]),2) for i,f in [(5,600),(6,720),(7,835),(7,940)]],flush=True)
