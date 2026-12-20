"""Explore the first shared C-E transition, then replay complete phrases."""
from phrase_probe import *
import tempfile
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        files=[]
        from joint_fit import base
        for pct in (0,10,20,30,40,50,60,70,80,90,100,110,120):
            d=json.loads((root/'high1.json').read_text())
            d['main']=[a+(b-a)*pct/100 for a,b in zip(d['main'],base['main'])]
            fn=Path(tmp)/f'main{pct}.json'
            fn.write_text(json.dumps(d));files.append(str(fn))
        names=A.P.prepare(files)[1:]
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(phrase,[(n,.75,2250,40,[4,5]) for n in names])
            print([(Path(n).name,v) for n,v in zip(names,rows)],flush=True)
            for n,v in zip(names,rows):
                if len(v)!=2 or not all(a[0]=='target' for a in v):continue
                jobs=[(n,(.75,.75,r),2250,40,[4,5,6,5,4]) for r in (.79,.82,.85)]
                vals=pool.map(phrase,jobs)
                print(Path(n).name,vals,flush=True)
                if all(len(row)==5 and all(a[0]=='target' for a in row) for row in vals):
                    (root/(Path(n).name+'.json')).write_text(Path(n+'.json').read_text())
