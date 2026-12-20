from r18_growth import *
base19=models['R16E']
def impulse19(key):
    return np.fft.irfft(response(grid,base19,key)[0],L.NFFT)[:L.NFFT//2]
def assess(key):
    z=impulse19(key)
    try:
        rates=[float(pole(z,116.5*i*.815,2050,h)[0]) for i,h in [(5,600),(6,720),(7,835),(7,940)]]
    except AssertionError:return None
    freq=np.arange(1100.,3001.,5)
    zz=abs(np.fft.rfft(z,44100)[freq.astype(int)])
    return [key,rates,float(np.std(20*np.log10(zz)))]
if __name__=='__main__':
    keys=[None]+[(i,1.6,l) for i in range(10,160,10) for l in (40,65,88,107)]
    with get_context('fork').Pool(6) as pool:
        out=list(pool.imap(assess,keys))
    (root/'r19.json').write_text(json.dumps(out))
