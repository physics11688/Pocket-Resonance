from r26 import *
if __name__=='__main__':
    init('R26',candidate)
    with get_context('fork').Pool(4) as pool:
        print([drift(v['hz']) for v in pool.map(loop,[('R26',3,p,r,1) for p in (2250,3500) for r in (.75,.77)])])
