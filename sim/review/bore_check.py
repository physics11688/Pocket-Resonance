from comfort_trace import *
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        fn=Path(tmp)/'f.json';fn.write_text(json.dumps(base))
        names=A.P.prepare([str(fn)]+[str(root/(n+'.json')) for n in sys.argv[1:] if n!="--forte"])
        keys=[((a,b),p,t) for p in (2100,3750) for a in (.705,.735,.755,.775) for b in (.73,.755,.785,.815) for t in (60,100)]
        out=dict(keys=keys)
        with get_context('fork').Pool(7) as pool:
            for n in names:
                jobs=[(n,*k) for i,k in enumerate(keys) if n=="trumpet" or (out["trumpet"][i] and out["trumpet"][i]["settle_ms"] is not None)]
                values=iter(pool.map(analyze,jobs))
                out[Path(n).name]=[next(values) if n=="trumpet" or (out["trumpet"][i] and out["trumpet"][i]["settle_ms"] is not None) else "excluded" for i in range(len(keys))]
                print(Path(n).name,file=sys.stderr,flush=True)
        print(json.dumps(out,allow_nan=False))
