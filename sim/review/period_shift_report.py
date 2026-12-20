"""Shifted cases only. Report missing transitions separately, never count as zero."""
import json,statistics
from pathlib import Path
data=json.loads(Path(__file__).with_name('period_shift.json').read_text())
for method in ('period','fft30'):
    rows={(k,p,u):v[method] for (k,p,u),v in data}
    assert len(rows)==len(data)==40
    for n in ('S0','S5','S7'):
        by_shift=[]
        for w in (-2,2.5,4):
            delta=[]
            for p in (2000,4000):
                for up in (True,False):
                    for a,b in zip(rows['trumpet',p,up],rows[n+'_'+str(w),p,up]):
                        assert a is not None
                        delta.append(None if b is None else round(b-a))
            by_shift.append(delta)
        def mean_abs(values):
            v=[abs(x) for x in values if x is not None]
            return round(statistics.mean(v),1) if v else None
        all_d=sum(by_shift,[])
        print(method,n,'missing',all_d.count(None),'MAE',mean_abs(all_d),
              'shifts',list(map(mean_abs,by_shift)),
              'by transition',list(map(mean_abs,zip(*(d[i:i+4] for d in by_shift for i in (0,4))))),
              'max',max(abs(x) for x in all_d if x is not None))
        print(by_shift)
