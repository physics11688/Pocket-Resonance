"""Recheck shortlisted shapes, no changes to pressure, lip settings or detectors."""
from g_gate import shapes, measure as glide_measure
from shift_check import read
from low_attack import *
if __name__=='__main__':
    mode=sys.argv[1]
    models=shapes();ds={n:models[n] for n in sys.argv[2:]}
    if mode=='pair':
        run(ds,read('low_pair_results.json')['keys'])
    else:
        if mode=='shift':
            ds={n+'_'+str(w):dict(d,_warp_cents=w) for n,d in ds.items() for w in (-2,2.5,4)}
        with F.Pool(6) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
        with F.Pool(7) as pool:
            if mode in ('shift','glide'):
                keys=[(k,p,u) for k in ['trumpet',*ds] for p in (2000,4000) for u in (True,False)]
                data=list(zip(keys,pool.map(glide_measure,keys,chunksize=1)))
            elif mode=='notes':
                data={}
                for n,d in ds.items():
                    dc,db=F.static(d,n)
                    data[n]=dict(dc=dc,loud=db,hits=[v[2] for v in pool.map(F._onset,[(n,i) for i in range(7)])])
            else:
                data=read('dual_alt_extra.json' if mode=='extra' else 'dual_alt.json')
                for n,d in ds.items():
                    (root/(n+'.json')).write_text(json.dumps(d,indent=2))
                    data[n]=pool.map(trial_attack,[(n,*key) for key in data['keys']])
        print(json.dumps(data,allow_nan=False,default=float))
