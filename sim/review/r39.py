from r37 import *
import r38_ramp as ramp
import r38 as t

def shape(i,d):
    m=copy.deepcopy(models['D'])
    m['main'][i]+=d
    return m

def screen(job):
    m=shape(*job)
    init('scan',m)
    vals=[ramp.trial(('scan',s,20))[1] for s in (7,9)]
    cents=t.trial(('scan',2,9,0))[4][-1][1]
    return [job,vals,cents,run(m,0,39001)['over_at_10pct'],round(noise(m),3)]

if __name__=='__main__':
    t.par=settings(20)
    with get_context('fork').Pool(7) as pool:
        out=pool.map(screen,[(0,0)]+[(i,d) for i in range(14) for d in (-.25,.25)],chunksize=1)
    print(out[0])
    for row in sorted(out,key=lambda a:sum(x or 2000 for x in a[1]))[:12]:print(row)
    (root/'r39.json').write_text(json.dumps(out))
