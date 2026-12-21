from r36_scan import *
import r34
models36={'R36A':shape(1,-.2)}
if __name__=='__main__':
    execute(models36,[round(i*44100/582.5/12) for i in range(12)],'r36_phase.json')
    r34.par=r.par
    jobs=[('R36A',s,t,ms,c) for ms,c in [(50,False),(150,False),(50,True)] for i in range(2,6) for s,t in [(i,i+1),(i+1,i)]]
    with get_context('fork').Pool(7) as pool:out=list(zip(jobs,pool.map(r34.trial,jobs,chunksize=1)))
    (root/'r36_check.json').write_text(json.dumps(out))
    for i in range(0,24,8):print([v[2:4] for k,v in out[i:i+8]])
