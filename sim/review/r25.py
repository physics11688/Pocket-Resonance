from r24f import *
def design(d,l):
    m=copy.deepcopy(modelsF['F'])
    m['termination'].update(absorber_d_mm=d,absorber_L_mm=l)
    return m
def test(k):
    init('probe',design(*k))
    return [k,[slot(('probe',8,p,r)) for p,r in [(3450,.868),(3050,.868),(3525,.866)]]]
if __name__=='__main__':
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(test,[(d,l) for d in (1.8,2.25,2.7,3.2) for l in (76,80,84,88,92,96,100)],chunksize=1)
    (root/'r25.json').write_text(json.dumps(rows))
    for k,v in rows:
        if all(t for t,c in v):print(k,v)
