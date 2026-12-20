from r10_dual import *
def pair(item):
    diameter,k=item
    m['termination']['absorber_d_mm']=diameter
    return [diameter,*test(k)]
if __name__=='__main__':
    with F.Pool(6) as pool:
        rows=pool.map(pair,[(d,[p,1.4,100]) for d in (1.4,1.8) for p in (32,56,80)])
    (root/'r10_split.json').write_text(json.dumps(rows,allow_nan=False))
    for d,k,s,h in rows:print(d,k,[x[1] for x in s],h)
