from ts_hold import *
prior=json.loads((root/'tf_variants.json').read_text())
old=json.loads((root/'tf_final.json').read_text())
# low starts, original sweeps, upper partial starts, additional G sweeps
upper=[('base',i,p,r,0) for i in (4,5,6) for p in (1750,2750,3250) for r in (.73,.77,.79,.83)]
extra=[(v,3,p,r,1) for v in ('base','narrow') for p in (1800,3200) for r in (.75,.77,.79,.81)]
def run(n,m,keys):
    if m:L._Z.update([prep((n,m))])
    with F.Pool(7) as pool:
        return pool.map(trial,[(n,*k) for k in keys],chunksize=1)
if __name__=='__main__':
    keys=prior['keys']+prior['sweeps']+upper+extra
    out=dict(keys=keys)
    for n,m,cache in [('trumpet',None,prior['trumpet']),('TS2',ts,old['TS2'])]:
        out[n]=cache+run(n,m,upper+extra)
        print(n,flush=True)
    (root/'ts_hold_reference.json').write_text(json.dumps(out,allow_nan=False))
