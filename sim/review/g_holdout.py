"""Extra from-rest grid, no retuning. Linux fork."""
from pitch_priority import pitch,F,root,json,prep
from math import log2
if __name__=='__main__':
    a=json.loads((root/'g_feedback.json').read_text())
    ds={n:a[n+'_geometry'] for n in ('GF1','GF2')}
    ds['DA23']=json.loads((root/'DA23.json').read_text())
    with F.Pool(3) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    with F.Pool(7) as pool:
        for i in (2,3,4,5,6):
            keys=[(p,r) for p in (2000,3000) for r in (.72,.76,.80,.84)]
            for n in ds:
                hz=pool.map(pitch,[(n,i-2,p,r) for p,r in keys])
                e=[round(1200*log2(f/(116.5*i)),1) if f else None for f in hz]
                print(i,n,sum(v is not None and abs(v)<=30 for v in e),e,flush=True)
