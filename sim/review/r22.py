from r21 import *
def variant(k):
    m=copy.deepcopy(base19)
    if isinstance(k,int):m['main'][k]+=.35
    elif k:m['termination']['absorber_L_mm']=k
    return m
def trial(k):
    m=variant(k)
    init('scan',m)
    return [k,[slot(('scan',i,3400,.86)) for i in (7,8)]]
if __name__=='__main__':
    with get_context('fork').Pool(7) as pool:
        out=pool.map(trial,[None,*range(16),68.,74.,80.,84.,88.,96.,100.,106.],chunksize=1)
    for v in out:print(v)
    (root/'r22.json').write_text(json.dumps(out))
