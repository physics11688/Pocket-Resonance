from r40_candidates import *
def adjust(i,d):
    m=copy.deepcopy(finalists['M'])
    m['main'][i]+=d
    return m
def slur(j):
    m=adjust(*j)
    init('test',m)
    return [j,r.trial(('test',5,4,50,0,False,0)),t.trial(('test',4,9,0))[2]]
if __name__=='__main__':
    t.par=r.par=settings(20)
    with get_context('fork').Pool(7) as pool:
        out=pool.map(slur,[(i,d) for i in range(14) for d in (-.18,.18)],chunksize=1)
    (root/'r40_slur.json').write_text(json.dumps(out))
    for v in sorted(out,key=lambda a:a[1][3])[:8]:print(v)
