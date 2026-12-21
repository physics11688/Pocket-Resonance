import r34 as r
import numpy as np
def check(job):
    p=r.play(*job)[88200:]
    w=np.lib.stride_tricks.sliding_window_view(p,1764)[::441]
    rms=w.std(1)
    return [r.longest(rms<th) for th in (20,50,100,200)]
if __name__=='__main__':
    r.par=r.settings(20)
    r.init('F',r.modelsF['F'])
    r.L.impulse('trumpet')
    jobs=[(n,5,4,ms,c) for ms,c in [(50,False),(150,False),(50,True)] for n in ('trumpet','F')]
    with r.get_context('fork').Pool(6) as pool:out=list(zip(jobs,pool.map(check,jobs)))
    print(out)
    (r.root/'r34_gap.json').write_text(r.json.dumps(out))
