"""Two local radius changes from L4; no changes to chambers. Linux fork."""
from low_attack import *
ref=json.loads((root/'low_pair_results.json').read_text())
gs=[(k,v) for k,v in zip(ref['keys'],ref['results']['trumpet']) if k[0]==1 and v[0]>0 and abs(1200*np.log2(v[0]/353.5))<=100]
def variants2():
    out={}
    for j,(i,v) in enumerate([(0,.16),(0,.22),(4,-.09),(4,-.14)]):
        for k,(l,w) in enumerate([(13,-.10),(5,.1),(8,.10),(2,-.08)]):
            d=candidates()['L4_-1']
            d['main'][i]+=v;d['main'][l]+=w
            out[f'DA{j}{k}']=d
    return out
def scan(item):
    n,d=item
    k,z=prep(item);F.L._Z[k]=z
    a=[trial_attack((n,p,r))[1] for p,r in [(1250,.84),(1750,.84),(2250,.68)]]
    good=[]
    for key,v in gs:
        f=trial((n,*key))[0]
        good.append(int(f>0 and abs(1200*np.log2(f/v[0]))<=10))
    print(n,a,sum(good),file=sys.stderr,flush=True)
    return n,[a,good]
if __name__=='__main__':
    ds=variants2()
    if len(sys.argv)==1:
        with F.Pool(7) as pool:print(json.dumps(dict(pool.map(scan,ds.items(),chunksize=1))))
    else:
        ds={k:ds[k] for k in sys.argv[2:]}
        if sys.argv[1]=='feel':print(json.dumps(F.feel_many(ds,7),default=float))
        elif sys.argv[1]=='pair':run(ds,ref['keys'])
        else:
            data=json.loads((root/'low_attack.json').read_text())
            with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
            with F.Pool(7) as pool:
                for k,d in ds.items():
                    (root/(k+'.json')).write_text(json.dumps(d,indent=2))
                    data[k]=pool.map(trial_attack,[(k,*t) for t in data['keys']])
            print(json.dumps(data))
