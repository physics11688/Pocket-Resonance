"""Reproduce zcompare metric via R14 response. No lip model in peak estimate."""
from r41_shapes import options,finalists,models,response,L,np,json,root
def peak(f,z):
    a=np.log(abs(z))
    out=[]
    for i in range(2,9):
        ix=np.where((f>116.5*i*.92)&(f<116.5*i*1.08))[0]
        j=ix[np.argmax(a[ix])]
        l,c,r=a[j-1:j+2]
        assert c>=max(l,r)
        out.append(f[j]+.25*np.clip(.5*(l-r)/(l-2*c+r),-.5,.5))
    return np.array(out)
if __name__=='__main__':
    f=np.arange(60,1700,.25)
    ref=L.impedance('trumpet',f)
    p=peak(f,ref)
    out={'ref_hz':p.tolist()}
    for name,m in [('R37D',models['D']),('R40Q',finalists['Q']),('R40P',finalists['P']),('R41C',options['C'])]:
        for sh in (0,2.5):
            z=response(f/2**(sh/1200),m)[0]
            q=peak(f,z)
            ix=np.arange(360,5560,4)
            w=np.clip(abs(ref[ix])/np.median(abs(ref[ix])),.2,20)
            rms=np.sqrt(np.average((20*np.log10(abs(z[ix]/ref[ix])))**2,weights=w))
            v=dict(rms=float(rms),hz=q.tolist(),cent=(1200*np.log2(q/p)).tolist())
            out[name+'_'+str(sh)]=v
            print(name,sh,round(rms,3),np.round(v['cent'],1))
    print(p)
    (root/'r42.json').write_text(json.dumps(out,indent=2))
