"""Check a frozen shortlist against the same C4 attack, pitch and resistance grids."""
from shift_scan import *
def read(name):return json.loads((root/name).read_text())
if __name__=='__main__':
    mode=sys.argv[1]
    ds={n:designs()[n] for n in sys.argv[2:]}
    if mode=='pair':
        run(ds,read('low_pair_results.json')['keys'])
    else:
        with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
        with F.Pool(7) as pool:
            if mode=='notes':
                data={}
                for n,d in ds.items():
                    dc,db=F.static(d,n)
                    starts=pool.map(F._onset,[(n,i) for i in range(7)])
                    data[n]=dict(dc=dc,loud=db,hits=[v[2] for v in starts])
            else:
                data=read('dual_alt_extra.json' if mode=='extra' else 'dual_alt.json')
                for n,d in ds.items():
                    (root/(n+'.json')).write_text(json.dumps(d,indent=2))
                    data[n]=pool.map(trial_attack,[(n,*key) for key in data['keys']])
        print(json.dumps(data,allow_nan=False))
