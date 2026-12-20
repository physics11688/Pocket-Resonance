from transfer_fit import *
a=json.loads((root/'transfer_fit.json').read_text())
x=np.array(base['main'][:14])
y=np.array(a['TF1']['main'][:14])
mid=shape(((x+y)/2).round(5))
n='TF2'
L._Z.update([prep((n,mid))])
with F.Pool(7) as pool:
    rows=pool.map(start,[(n,*key) for key in a['keys']],chunksize=1)
    sweep=pool.map(loop,[(n,*key) for key in a['sweep_keys']],chunksize=1)
(root/'transfer_mid.json').write_text(json.dumps(dict(TF2=mid,starts=rows,sweeps=sweep),allow_nan=False))
