from tf_variants import *
from tf_quiet import evaluate
a=json.loads((root/'tf_variants.json').read_text())
if __name__=='__main__':
    key=json.loads((root/'tf_quiet.json').read_text())[0][0]
    model=evaluate(key)[-1]
    L._Z.update([prep(('TS2',model))])
    with F.Pool(7) as pool:
        rows=pool.map(trial,[('TS2',*k) for k in a['keys']+a['sweeps']],chunksize=1)
    (root/'tf_final.json').write_text(json.dumps(dict(model=model,TS2=rows),allow_nan=False))
