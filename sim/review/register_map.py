"""Linux fork. Independent starts, no externally imposed periodic excitation."""
from pitch_priority import pitch,F,root,json,prep
if __name__=='__main__':
    ds={'DA23':json.loads((root/'DA23.json').read_text()),'C16':json.loads((root.parent/'results/pmc_c13.json').read_text())}
    keys=[(i,p,r/100) for i in (0,1) for p in range(1000,4001,500) for r in range(64,89,2)]
    with F.Pool(2) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    data=dict(keys=keys)
    with F.Pool(7) as pool:
        for n in ('trumpet',*ds):
            data[n]=pool.map(pitch,[(n,*k) for k in keys],chunksize=2)
            print(n,flush=True)
    (root/'register_map.json').write_text(json.dumps(data,allow_nan=False))
