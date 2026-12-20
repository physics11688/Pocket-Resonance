from tf_variants import *
from transfer_fit import ratio,freq,ref
import math,copy
ts=json.loads((root/'tf_final.json').read_text())['model']
def drift(h):
    if not all(h[:3]):return 9999.
    return max(abs(1200*math.log2(f/h[0])) for f in h[:3])
def scan(item):
    n,m=item
    L._Z.update([prep(item)])
    traces=[trial((n,v,3,2500,.78,1)) for v in ('base','narrow')]
    err=float(np.sqrt(np.mean(abs(F.EV.z_of(F._file(m,n),freq)/ref-1)**2)))
    return dict(model=m,traces=traces,err=err,worst=max(map(drift,traces)))
if __name__=='__main__':
    models={'TS2':ts}
    for i in range(14):
        for sign in [-1,1]:
            a=copy.deepcopy(ts)
            a['main'][i]+=.12*sign
            models[f'H{i}_{sign}']=a
    with F.Pool(7) as pool:
        data=dict(zip(models,pool.map(scan,models.items(),chunksize=1)))
    for k in sorted(data,key=lambda n:data[n]['worst']):
        print(k,round(data[k]['worst'],2),round(data[k]['err'],3),flush=True)
    (root/'ts_hold.json').write_text(json.dumps(data,allow_nan=False))
