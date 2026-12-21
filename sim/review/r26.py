from r25_check import *
from statistics import mean
c22=mix(0)
candidate=copy.deepcopy(modelsF['F'])
candidate['main'][:16]=(.7*np.array(candidate['main'][:16])+.3*np.array(c22['main'][:16])).round(5).tolist()
models26={"R26":candidate}
def compare(keys,ref,rows):
    def metrics(pairs):
        valid=[(a[1],b[1]) for a,b in pairs if None not in a+b]
        return dict(total=len(pairs),stable=sum(None not in b for a,b in pairs),paired=len(valid),
                    natural=sum(None not in b and abs(b[1])<=30 for a,b in pairs),
                    relative=sum(abs(b-a)<=30 for a,b in valid),
                    both=sum(abs(b-a)<=30 and abs(b)<=30 for a,b in valid),
                    bias=[round(mean(v),2) for v in zip(*[(b,b-a) for a,b in valid])])
    triples=list(zip(keys,ref,rows,strict=True))
    assert all(k[0] in PRIMARY for k in keys)
    return {i:metrics([(a,b) for k,a,b in triples if i==k[0] or i=='all']) for i in (*PRIMARY,'all')}
if __name__=='__main__':
    src=json.loads((root/'r25_validate.json').read_text())
    keys=src['keys']
    runs={n:src[n]['rows'] for n in ('F','R25A','R25B')}
    for n,m in [('trumpet',None),('R26',candidate),('C22',c22)]:
        if m:init(n,m)
        with get_context('fork').Pool(7) as pool:
            runs[n]=pool.map(slot,[(n,*k) for k in keys],chunksize=1)
        for name,rows in runs.items():
            stats=compare(keys[:36],runs['trumpet'][:36],rows[:36])
            print(name,stats['all'],stats[3],rows[-4:],flush=True)
        (root/'r26.json').write_text(json.dumps(dict(keys=keys,model=candidate,runs=runs)))
