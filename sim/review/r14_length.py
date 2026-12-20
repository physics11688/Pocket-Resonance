from r14_acoustic import *
from r13_margin import run
c=json.loads((root.parent/'results/c19.json').read_text())
f=LP.freqs()
T,z,_=A.trumpet(2*np.pi*f)
x,y=A.zin_and_uout(T,z)
h=(np.arange(2,9)[:,None]*116.5+np.arange(-12,13,6)).ravel()
ref=response(h,c)[0]
def check(k):
    m=copy.deepcopy(c)
    m['termination']['bleed_d_mm']+=.5
    m['termination']['bleed_L_mm']+=k
    e=np.sqrt(np.mean(abs(response(h,m)[0]/ref-1)**2))
    return [k,float(max(LP.rel_dBA(f,response(f,m)[1],abs(x*y)))),float(e)]
if __name__=='__main__':
    with get_context('fork').Pool(4) as pool: rows=pool.map(check,range(-10,13,2))
    for r in rows:print(r)
    (root/'r14_length.json').write_text(json.dumps(rows))
