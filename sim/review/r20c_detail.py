from r20c_check import *
from scipy.ndimage import gaussian_filter1d
if __name__=='__main__':
    h=np.arange(1100.5,3000,1.)
    for n,k in dict(R16E=[],**candidates).items():
        z=multi(h,base19,k)[0]
        db=20*np.log10(abs(z))
        ir=impulse20(k)
        rates=[pole(ir,116.5*i*.815,2050,hz)[0] for i,hz in [(5,600),(6,720),(7,835),(7,940),(8,940)]]
        print(n,round(db.std(),4),round((db-gaussian_filter1d(db,60)).std(),4),np.round(rates,2),flush=True)
