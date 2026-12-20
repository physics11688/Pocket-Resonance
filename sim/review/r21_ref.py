from r21_check import *
if __name__=='__main__':
    keys=json.loads((root/'r21_hold.json').read_text())['keys']+[[i,3150,.855] for i in (7,8)]
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(slot,[('trumpet',*q) for q in keys],chunksize=1)
    print(rows)
    (root/'r21_ref.json').write_text(json.dumps(dict(keys=keys,rows=rows)))
