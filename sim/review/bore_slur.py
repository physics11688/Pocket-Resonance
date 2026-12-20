"""Local bore scan. Radius changes in mm, unchanged H1 termination."""
from comfort_fit import jobs,root,A,np,json,get_context,analyze,sys
def build(i,delta):
    d=json.loads((root/'high1.json').read_text())
    d['main'][i]+=delta
    return d
if __name__=='__main__':
    files=[]
    for i in range(16):
        for s in (-1,1):
            d=build(i,.12*s)
            if max(d['main'][:-1])>10:continue
            fn=root/f'bs{i}_{s}.json'
            fn.write_text(json.dumps(d));files.append(str(fn))
    names=A.P.prepare(files)[1:]
    tests=list(jobs())
    with get_context('fork').Pool(7) as pool:
        for ids in ([4,10,12],list(range(16))):
            rows=pool.map(analyze,[(n,*tests[i]) for n in names for i in ids],chunksize=1)
            scores={}
            for j,n in enumerate(names):
                vals=rows[j*len(ids):(j+1)*len(ids)]
                failed=[i for i,v in zip(ids,vals) if not v or v['settle_ms'] is None]
                scores[n]=len(failed)
                print(A.Path(n).name,failed,file=sys.stderr,flush=True)
            if len(ids)==3:names=sorted(names,key=scores.get)[:5]
            else:print(json.dumps(dict(zip([A.Path(n).name for n in names],np.array(rows,dtype=object).reshape(len(names),-1).tolist())),allow_nan=False))
