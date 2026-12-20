"""Compare sounded fourth-to-fifth partial intervals, not passive peaks."""
from trim_range import A,trial,get_context,Path,json,np
if __name__=='__main__':
    data=json.loads(Path(__file__).with_name('bore_balance.json').read_text())['validation']
    keys=data['keys']
    A.P.prepare([])
    with get_context('fork').Pool(5) as pool:
        ref=pool.map(trial,[('trumpet',*k) for k in keys if k[0] in (4,5)])
    models={'reference':dict(zip([tuple(k) for k in keys if k[0] in (4,5)],ref))}
    for name,v in data['results'].items():
        models[name]=dict(zip(map(tuple,keys),v['rows']))
    intervals=[]
    for i,r,p in keys:
        if i!=5 or [4,r,p] not in keys:continue
        if not all(m[j,r,p][0]=='target' for m in models.values() for j in (4,5)):continue
        intervals.append([r,p]+[float(1200*np.log2(m[5,r,p][1]/m[4,r,p][1])) for m in models.values()])
    x=np.array(intervals)[:,2:]
    print(json.dumps(dict(names=list(models),rows_ratio_Pa_cents=intervals,median=np.median(x,axis=0).tolist(),paired_delta=np.median(x-x[:,0:1],axis=0).tolist(),median_absolute_delta=np.median(abs(x-x[:,0:1]),axis=0).tolist()),allow_nan=False))
