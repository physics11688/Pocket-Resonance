"""Reference-only calibration. Tune lip settings per note, never reset state."""
from phrase_probe import *
import itertools
if __name__=='__main__':
    names=A.P.prepare([str(root/(n+'.json')) for n in ('high1','high4')])
    order=[4,5,6,5,4]
    jobs=[(r,p,ms,order) for r in itertools.product((.72,.75,.78),(.75,.78,.81),(.79,.82,.85))
          for p in (2250,2750) for ms in (40,)]
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(phrase,[('trumpet',*k) for k in jobs])
        good=[k for k,v in zip(jobs,rows) if len(v)==5 and all(a[0]=='target' for a in v)]
        print('ref',len(good),flush=True)
        tests=[(r,p,t,o) for r,p,_,o in good for t in (40,120)]
        out=dict(screen=list(zip(jobs,rows)),tests=tests)
        for n in names:
            vals=pool.map(phrase,[(n,*k) for k in tests])
            out[Path(n).name]=vals
            print(Path(n).name,sum(len(v)==5 and all(a[0]=='target' for a in v) for v in vals),flush=True)
        (root/'phrase_adapt.json').write_text(json.dumps(out,allow_nan=False))
