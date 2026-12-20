"""Uniform bore air, constant pressure/composition, Sutherland viscosity approximation."""
from trim_range import A, Path, tempfile, json, np
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    d=json.loads((root/'bore_balance.json').read_text())['validation']['results']['f']['design']
    air=A.P.Q7.E.A
    orig=air.C,air.RHO,air.ETA
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'f.json'
        fn.write_text(json.dumps(d))
        ev,_=A.P.Q7.load(str(fn))
        try:
            for t in [25,10,15,20,30,35]:
                k=(273.15+t)/298.15
                air.C,air.RHO,air.ETA=orig[0]*k**.5,orig[1]/k,orig[2]*k**1.5*408.55/(273.15+t+110.4)
                grid=np.arange(2,9)[:,None]*116.5*k**.5+np.arange(-45,45.01,.1)
                m=A.P.Q7.E.Model(grid.ravel())
                peaks=[]
                for z in [m.zt,ev(m)[0]]:
                    y=np.log(abs(z.reshape(grid.shape)))
                    i=np.arange(7);j=y.argmax(axis=1)
                    assert min(j)>0 and max(j)<grid.shape[1]-1
                    a,b,c=[y[i,j+h] for h in (-1,0,1)]
                    peaks.append(grid[i,j]+.05*(a-c)/(a-2*b+c))
                if t==25: ref=np.array(peaks)
                shift=1200*np.log2(np.array(peaks)/ref)
                print(t,shift.mean(axis=1),max(abs(shift[0]-shift[1])),shift[:,3]-shift[:,2])
        finally:
            air.C,air.RHO,air.ETA=orig
