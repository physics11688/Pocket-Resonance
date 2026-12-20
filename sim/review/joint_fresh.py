"""Additional grid for f and frozen -1 mm trim. No conditioning on f."""
from joint_fit import *
from trim_range import trial
import tempfile
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'f.json';fn.write_text(json.dumps(base))
        names=A.P.prepare([str(fn),str(root/'trim16_-1.json')])
        jobs=[(i,r,p) for i in range(2,9) for r in (.727,.754,.782,.813,.849,.873) for p in (1900,2350)]
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(trial,[(n,*j) for n in names for j in jobs])
        print(json.dumps(dict(keys=jobs,rows=[rows[i:i+len(jobs)] for i in range(0,len(rows),len(jobs))]),allow_nan=False))
