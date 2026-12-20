from r24 import *
from priority_report import PRIMARY,report
models24=json.loads((root/'r24.json').read_text())
def evaluate(models,keys,path):
    out=dict(keys=keys)
    for n,m in models.items():
        init(n,m)
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(slot,[(n,*k) for k in keys],chunksize=1)
            hold=[drift(v['hz']) for v in pool.map(loop,[(n,3,p,r,1) for p in (2250,3500) for r in (.75,.77)])]
        out[n]=dict(rows=rows,hold=hold)
        print(n,max(hold),[(v['pitch30'],v['stable'],v['median_ms']) for v in report(keys[:-4],rows[:-4]).values()],rows[-4:],flush=True)
        (root/path).write_text(json.dumps(out))
if __name__=='__main__':
    keys=[k for k in json.loads((root/'r23d_hold.json').read_text())['keys'] if k[0] in PRIMARY]
    evaluate(models24,keys,'r24_check.json')
