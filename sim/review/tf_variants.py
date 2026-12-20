"""One-at-a-time perturbations, fixed Q. Linux fork."""
from tf_size import tf,shrink,F,root,json,np,prep,L,loop,start
default=L.LIP.copy()
profiles={'base':(1,1,1),'soft':(.85,1,1),'stiff':(1.15,1,1),
          'light':(1,.85,1),'heavy':(1,1.15,1),'narrow':(1,1,.7),'wide':(1,1,1.3)}
def trial(job):
    n,profile,i,pm,r,d=job
    k,m,h=profiles[profile]
    s=(k/m)**.5
    # mu in simulate and loop scales as mu300/fl. Cancel the fl change.
    L.LIP.update(mu300=default['mu300']*m*s,h0=default['h0']*h)
    return loop((n,i,pm,r*s,d))['hz'] if d else start((n,i,pm,r*s))
if __name__=='__main__':
    ds={'TF1':tf,'TS1':shrink((.85,.85))}
    keys=[(v,i,p,r,0) for v in profiles for i in (2,3) for p in (1500,3000) for r in (.74,.82)]
    sweeps=[(v,i,2500,.78,1) for v in profiles for i in (2,3)]
    data=dict(keys=keys,profiles=profiles,sweeps=sweeps,TS1=ds['TS1'])
    with F.Pool(2) as pool:L._Z.update(dict(pool.map(prep,ds.items())))
    with F.Pool(7) as pool:
        for n in ['trumpet',*ds]:
            data[n]=pool.map(trial,[(n,*k) for k in keys+sweeps],chunksize=1)
            print(n,flush=True)
    (root/'tf_variants.json').write_text(json.dumps(data,allow_nan=False))
