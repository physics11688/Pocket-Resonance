from r18 import *
if __name__=='__main__':
    for n,m in models.items():
        init(n,m)
        for i in (5,6,7):
            f=116.5*i+np.arange(-35,35,.1)
            z=response(f,m)[0]
            j=np.argmax(abs(z))
            print(n,i,round(f[j],2),round(abs(z[j])/1e6,3),round(np.angle(z[350],deg=True),2))
            x=L.simulate(n,116.5*i*.815,2050,T=.6)[0]
            for w in x.reshape(6,-1):
                sp=abs(np.fft.rfft((w-w.mean())*np.hanning(len(w))))*4/len(w)
                j=np.argmax(sp[10:120])+10
                print(j*10,round(sp[j],2),end=' / ')
            print()
