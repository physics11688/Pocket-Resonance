from r43 import *
from r43_play import check
if __name__=='__main__':
    designs={n:json.loads((root/('r43'+n+'.json')).read_text()) for n in 'ab'}
    out={}
    for n,m in dict(c=base,**designs).items():
        v=metrics(m)
        v['dc_independent']=[run(m,0,k) for k in range(43101,43107)]
        print(n,sum(x['over_at_10pct'] for x in v['dc_independent']),flush=True)
        out[n]=v
    (root/'r43_metrics.json').write_text(json.dumps(out,indent=1))
    check(designs,'r43_designs.json')
