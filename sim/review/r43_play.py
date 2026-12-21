from r41_shapes import *
import r34

def check(designs,file):
    t.par=r34.par=settings(20)
    for n,m in designs.items():
        if m:init(n,m)
        else:L.impulse(n)
    out={}
    with get_context('fork').Pool(7) as pool:
        for n in designs:
            b=pool.map(t.trial,[(n,i,9,0) for i in range(2,7)]+[(n,3,9,-200)],chunksize=1)
            a=pool.map(r34.trial,[(n,s,u,50,False) for i in range(2,6) for s,u in [(i,i+1),(i+1,i)]],chunksize=1)
            out[n]=dict(notes=b,slurs=a)
            print(n,[(v[2],v[-1][-1][1]) for v in b],b[-1][3],[(v[2],v[3]) for v in a],flush=True)
    (root/file).write_text(json.dumps(out))
if __name__=='__main__':
    check({'trumpet':None,'C':options['C']},'r43_base.json')
