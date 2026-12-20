from joint_fit import *
from trim_range import trial
if __name__=='__main__':
    files=[]
    for delta in [-1,-3,-5,-7]:
        d=json.loads((root/'joint_16.json').read_text())
        d['termination']['absorber_L_mm']+=delta
        fn=root/f'trim16_{delta}.json'
        fn.write_text(json.dumps(d));files.append(str(fn))
    names=A.P.prepare(files)
    jobs=[(7,.84,1750),(7,.86,1750),(7,.86,2500),(8,.86,2500),(8,.86,2750),(5,.79,2500)]
    with get_context('fork').Pool(7) as pool:
        for n in names:
            print(Path(n).name,[r[1] for r in pool.map(trial,[(n,*j) for j in jobs])],flush=True)
