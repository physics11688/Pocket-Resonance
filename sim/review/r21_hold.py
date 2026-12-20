from r21_check import *
if __name__=='__main__':
    keys=[(i,p,r) for i in (7,8) for p in (2800,3400) for r in (.835,.85,.86,.87)]
    data=dict(keys=keys)
    for n,k in dict(R16E=[],**candidates).items():
        L._Z[n]=impulse20(k)
        with get_context('fork').Pool(7) as pool:
            data[n]=pool.map(slot,[(n,*q) for q in keys],chunksize=1)
        print(n,data[n],flush=True)
    (root/'r21_hold.json').write_text(json.dumps(data))
