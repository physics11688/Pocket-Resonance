"""Exploratory chamber volume sweep at fixed bore. Reuses reference successes."""
from comfort_trace import *
def jobs():
    for file in ('comfort_trace.json','comfort_forte.json'):
        d=json.loads((root/file).read_text())
        for (r,p,t),v in zip(d['keys'],d['trumpet']):
            if v and v['settle_ms'] is not None:
                yield (tuple(r) if isinstance(r,list) else r,p,t)
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        files=[]
        for delta in (.06,.09,.12,.15,.18):
            d=json.loads((root/"high1.json").read_text())
            d["main"][5]+=delta
            fn=Path(tmp)/f"r{delta}.json";fn.write_text(json.dumps(d));files.append(str(fn))
        names=A.P.prepare(files)[1:]
        out={}
        with get_context('fork').Pool(7) as pool:
            for n in names:
                vals=pool.map(analyze,[(n,*j) for j in jobs()])
                out[Path(n).name]=vals
                print(Path(n).name,[i for i,v in enumerate(vals) if not v or v['settle_ms'] is None],file=sys.stderr,flush=True)
        print(json.dumps(out,allow_nan=False))
