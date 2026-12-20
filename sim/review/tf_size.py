from transfer_fit import *
from copy import deepcopy
tf=json.loads((root/'transfer_fit.json').read_text())['TF1']
def shrink(key):
    a=deepcopy(tf)
    for i,v in enumerate(key,1):
        a['termination'][f'chamber{i}_cc']*=v
    return a
def measure(k):
    a=shrink(k)
    dc,loud=F.static(a,'size_%g_%g'%tuple(k))
    z=ratio(a)
    return [k,sum(a['termination'][f'chamber{i}_cc'] for i in (1,2)),dc,loud,float(np.sqrt(np.mean(abs(z-1)**2)))]
if __name__=='__main__':
    with F.Pool(5) as pool:
        rows=pool.map(measure,[(x,y) for x in (1,.85,.7,.55,.4) for y in (1,.85,.7,.55,.4)])
    (root/'tf_size.json').write_text(json.dumps(rows,allow_nan=False))
    for r in rows: print(r[0],np.round(r[1:],3))
