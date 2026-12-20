"""Paired checks on unchanged low-register grids and common resonance offsets."""
from branch_slur import *
def load(p):return json.loads((root/p).read_text())
if __name__=='__main__':
    mode=sys.argv[1]
    ds={n:branches()[n] for n in sys.argv[2:]}
    if mode=='shift':
        cases={n+'_'+str(w):dict(d,_warp_cents=w) for n,d in ds.items() for w in (-2,2.5,4)}
        with F.Pool(7) as pool:print(json.dumps(dict(pool.map(glide,cases.items(),chunksize=1)),default=float))
    elif mode=='pair':run(ds,load('low_pair_results.json')['keys'])
    else:
        with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
        with F.Pool(7) as pool:
            if mode=='notes':
                results={}
                for k,d in ds.items():
                    dc,db=F.static(d,k)
                    starts=pool.map(F._onset,[(k,i) for i in range(7)])
                    results[k]=dict(dc=dc,loud=db,hits=[v[2] for v in starts])
                print(json.dumps(results))
            else:
                data=load('dual_alt_extra.json' if mode=='extra' else 'dual_alt.json')
                for k,d in ds.items():
                    (root/(k+'.json')).write_text(json.dumps(d,indent=2))
                    data[k]=pool.map(trial_attack,[(k,*key) for key in data['keys']])
                print(json.dumps(data))
