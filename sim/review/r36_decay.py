from r36_check import *
from scipy.signal import find_peaks,peak_widths
if __name__=='__main__':
    h=np.arange(350.,670.,.05)
    for n,m in dict(trumpet=None,F=modelsF['F'],**models36).items():
        z=abs(response(h,m)[0] if m else L.impedance(n,h))
        for f0 in (466,582.5):
            peaks=find_peaks(z)[0]
            j=min(peaks,key=lambda j:abs(h[j]-f0))
            a=np.where(z[:j]<z[j]/np.sqrt(2))[0][-1]
            b=j+np.where(z[j:]<z[j]/np.sqrt(2))[0][0]
            print(n,round(h[j],2),round(h[j]/(h[b]-h[a]),2),round(1000/(np.pi*(h[b]-h[a])),2))
