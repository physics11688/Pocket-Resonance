from r10_dual import *
def pressure(a):
    dc=C.Q7.load(F._file(a,'dc_dual'))[1]
    return max((C.R.mp(q)+dc(q))/(C.R.mp(q)+C.R.trumpet(q)) for q in np.arange(1,6)*1e-4)
if __name__=='__main__':
    rows=json.loads((root/'r10_screen.json').read_text())
    rows=[row for row in rows if all(x[0]!=None and abs(x[0])<100 and x[1]!=None for x in row[1])]
    key=min(rows,key=lambda r:sum(abs(x[1]-y) for x,y in zip(r[1],[190,140]))+5*max(0,r[2]-30))[0]
    print(key,flush=True)
    init(key)
    keys=base9['keys']+base9['sweeps']
    with F.Pool(7) as pool:
        out=pool.map(trial,[('dual',*k) for k in keys],chunksize=1)
    fl=F.LP.freqs()
    g=load(split(fl,key[0]),*key[1:])[1]
    gt=C.E.Model(fl).gt
    loud=max(max(F.LP.rel_dBA(fl,g,gt,pm=p)) for p in (3000.,5000.))
    rng=np.random.default_rng(7)
    dc=[pressure(m)]+[pressure(F.perturb(m,rng)) for _ in range(100)]
    data=dict(key=key,rows=out,dc=dc,loud=float(loud))
    (root/'r10_check.json').write_text(json.dumps(data,allow_nan=False))
    print('dc',dc[0],max(dc),sum(v>1.05 for v in dc[1:]),'loud',loud)
