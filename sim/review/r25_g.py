from r25 import *
if __name__=='__main__':
    keys=[(3,p,r) for p in (2125,3325) for r in (.75,.77,.792,.817,.849)]
    out=dict(keys=keys)
    for n,m in [('trumpet',None),('R16E',base19),('C22',mix(0)),('R24F',modelsF['F'])]:
        if m:init(n,m)
        with get_context('fork').Pool(6) as pool:
            out[n]=pool.map(slot,[(n,*k) for k in keys])
        print(n,out[n],flush=True)
    (root/'r25_g.json').write_text(json.dumps(out))
