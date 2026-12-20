from ts_hold_check import *
if __name__=='__main__':
    results=json.loads((root/'ts_hold_reference.json').read_text())
    candidates=json.loads((root/'ts_hold_fit.json').read_text())
    candidates.update(json.loads((root/"ts_hold_mix.json").read_text()))
    name=min(candidates,key=lambda n:(max(30,candidates[n]['worst']),candidates[n]['err']))
    print(name,flush=True)
    m=candidates[name]['model']
    results[name]=run(name,m,results['keys'])
    data=dict(name=name,rows=results[name],static=F.static(m,name))
    (root/'ts_hold_eval.json').write_text(json.dumps(data,allow_nan=False))
