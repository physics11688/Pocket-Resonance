from r41_shapes import *
import r34
if __name__=='__main__':
    r34.par=settings(20)
    designs={'Q':finalists['Q'],'C':options['C']}
    for n,m in designs.items():init(n,m)
    jobs=[(n,s,t,ms,c) for n in designs for ms,c in [(50,False),(150,False),(50,True)] for i in range(2,6) for s,t in [(i,i+1),(i+1,i)]]
    with get_context('fork').Pool(7) as pool:out=list(zip(jobs,pool.map(r34.trial,jobs,chunksize=1)))
    (root/'r41_all.json').write_text(json.dumps(out))
    for j in range(0,24,8):
        for k in (j,j+24):print(j,k,[v[2:4] for _,v in out[k:k+8]])
