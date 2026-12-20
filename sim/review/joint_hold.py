"""Compare E retention after a successful start. Linux fork."""
from joint_fit import *
import g02_retention as G
import sys,tempfile
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'f.json';fn.write_text(json.dumps(base))
        names=A.P.prepare([str(fn)]+[str(Path(s).resolve()) for s in sys.argv[1:]])
        jobs=[(n,5,r,p,s,100,.18) for n in names for r in (.76,.79,.84) for p in (1750,2500) for s in (-1,1)]
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(G.run,jobs)
        for row in rows:
            row['name']=Path(row['name']).name
            row.pop('rows',None)
            row.pop('initial',None)
        print(json.dumps(rows,allow_nan=False))
