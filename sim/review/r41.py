from r40_combo import *
def make(*mods):
    m=copy.deepcopy(finalists['Q'])
    for i,d in mods:m['main'][i]+=d
    return m
def screen(j):
    init('test',make(j))
    return [j,r.trial(('test',5,4,50,0,False,0))[3:],t.trial(('test',4,9,0))[2]]
if __name__=='__main__':
    t.par=r.par=settings(20)
    with get_context('fork').Pool(7) as pool:
        out=pool.map(screen,[(i,d) for i in range(14) for d in (-.2,.2)],chunksize=1)
    (root/'r41.json').write_text(json.dumps(out))
    for j,v,a in out:
        if v[0]<=130 or v[2]>-5:print(j,v,a)
