from r23_check import *
from scipy.signal import find_peaks
if __name__=='__main__':
    h=np.arange(550.,1130.,.1)
    for n,m in dict(R22A=variant(1),**models23).items():
        z=abs(response(h,m)[0])
        print(n,[(round(float(h[i]),1),round(float(z[i]/1e6),2)) for i in find_peaks(z)[0]])
