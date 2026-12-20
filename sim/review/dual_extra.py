"""Separate C4 pressure and lip settings. Keep original detector thresholds."""
from dual_attack import *
if __name__=='__main__':
    ds={'L4_-1':candidates()['L4_-1'],**{n:variants2()[n] for n in sys.argv[1:]}}
    keys=[(p,r) for p in (1400,1950,2600) for r in (.69,.735,.765,.805,.835,.855)]
    with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    data=dict(keys=keys)
    with F.Pool(7) as pool:
        for k in ['trumpet',*ds]:
            data[k]=pool.map(trial_attack,[(k,*t) for t in keys])
    print(json.dumps(data))
