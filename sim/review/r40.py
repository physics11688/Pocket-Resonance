from r39_final import *
def change(*mods):
    m=copy.deepcopy(cases['K'])
    for i,d in mods:m['main'][i]+=d
    return m
def probe(mods):
    m=change(*mods)
    init('probe',m)
    e=t.trial(('probe',5,9,0))[4][-1][1]
    g=t.trial(('probe',3,9,-200))[3]
    a=ramp.trial(('probe',7,20))[1]
    return [mods,e,g,a,run(m,0,40001)['over_at_10pct']]
def scan(jobs,file):
    t.par=settings(20)
    with get_context('fork').Pool(7) as pool:
        out=pool.map(probe,jobs,chunksize=1)
    (root/file).write_text(json.dumps(out))
    for v in out:print(*v)
if __name__=='__main__':
    scan([[(i,d)] for i in range(14) for d in (-.18,.18)],'r40.json')
