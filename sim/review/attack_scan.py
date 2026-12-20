from low_attack import *
def design(i,s):
    a=candidates()['L4_-1']
    a['main'][i]+=.25*s
    return a
def scan(item):
    n,d=item
    k,z=prep(item);F.L._Z[k]=z
    vals=[trial_attack((n,p,r)) for p,r in [(1250,.84),(1750,.84),(2250,.68)]]
    print(n,vals,file=sys.stderr,flush=True)
    return n,vals
if __name__=='__main__':
    ds={f'a{i}_{s}':design(i,s) for i in range(0,14,2) for s in (-1,1)}
    with F.Pool(7) as pool:print(json.dumps(dict(pool.map(scan,ds.items(),chunksize=1))))
