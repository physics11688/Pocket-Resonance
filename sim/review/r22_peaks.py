from r22_check import *
from scipy.signal import find_peaks
if __name__=='__main__':
    h=np.arange(750.,1130.,.1)
    for n,m in dict(R16E=base19,**models22).items():
        z=abs(response(h,m)[0])
        print(n,[(round(float(h[i]),1),round(float(z[i]/1e6),2)) for i in find_peaks(z)[0]])
