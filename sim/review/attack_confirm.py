from attack_scan import *
ds={'A4L':design(4,-1),'A0L':design(0,1)}
if __name__=='__main__':
    if 'feel' in sys.argv:print(json.dumps(F.feel_many(ds,7),default=float))
    elif 'pair' in sys.argv:
        keys=json.loads((root/'low_pair_results.json').read_text())['keys']
        run(ds,keys)
    else:
        out=json.loads((root/'low_attack.json').read_text())
        with F.Pool(2) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
        with F.Pool(7) as pool:
            for n,d in ds.items():
                (root/(n+'.json')).write_text(json.dumps(d,indent=2))
                out[n]=pool.map(trial_attack,[(n,*k) for k in out['keys']])
        print(json.dumps(out))
