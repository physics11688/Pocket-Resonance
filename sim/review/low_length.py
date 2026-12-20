from low_slow import *
def sweep(item):
    k,d=item
    name,z=prep(item)
    F.L._Z[name]=z
    return test(name)
if __name__=='__main__':
    ds={}
    for mm in (-4,0,2,4,6,8,10,12):
        a=candidates()['L4_-1']
        a['main'][-1]+=mm*.001
        ds['D'+str(mm)]=a
    with F.Pool(7) as pool:print(json.dumps(dict(pool.map(sweep,ds.items()))))
