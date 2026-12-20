"""In-memory length sensitivity on previous G4 reference hits only."""
import json, tempfile
from pathlib import Path
from multiprocessing import get_context
import numpy as np
from g4_growth import A,test

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    cases=[c for c in json.loads((root/'g4_growth.json').read_text())['cases'] if c[3][0]=='target']
    src=['c08_try_a2','c08_try_g4']
    files=[]
    with tempfile.TemporaryDirectory() as tmp:
        for name in src:
            for mm in (4,8,12):
                d=json.loads((root.parent/'results'/(name+'.json')).read_text())
                d['main'][-1]+=mm/1000
                fn=Path(tmp)/(name+'_'+str(mm)+'.json')
                fn.write_text(json.dumps(d))
                files.append(str(fn))
        names=A.P.prepare(files)[1:]
        with get_context('fork').Pool(7) as pool:
            results=pool.map(test,[(n,*c[:3]) for n in names for c in cases])
    out={}
    for j,n in enumerate(['C09','C10']):
        for mm in (0,4,8,12):
            start=(3*j+mm//4-1)*len(cases)
            rows=[c[4+j] for c in cases] if not mm else results[start:start+len(cases)]
            err=[float(1200*np.log2(r[1]/c[3][1])) if r[0] in ('target','off_target') else None for r,c in zip(rows,cases)]
            out[n+'+'+str(mm)]=dict(target=sum(r[0]=='target' for r in rows),
              within10=sum(e is not None and abs(e)<=10 for e in err),
              slow_target=sum(c[2]==40 and r[0]=='target' for r,c in zip(rows,cases)),
              both=sum(r[0]=='target' and abs(e)<=10 for r,e in zip(rows,err)),
              median_abs_cent=float(np.median([abs(e) for e in err if e is not None])),errors=err)
    print(json.dumps(out,allow_nan=False))
