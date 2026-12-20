from r21_check import *
from r21 import test
if __name__=='__main__':
    opts=[[[i,d+e,l+u] for i,d,l in candidates['R21D']] for e in (-.1,.1) for u in (-.5,.5)]
    with get_context('fork').Pool(4) as pool:out=list(zip(opts,pool.map(test,opts)))
    print(out)
    (root/'r21_tol.json').write_text(json.dumps(out))
