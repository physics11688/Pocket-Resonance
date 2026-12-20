"""DA23: joint length/branch scan. Equal weight per pressure and warp."""
from branch_slur import *
def designs():
    out={}
    for j,(length,diam,branch) in enumerate([(0,0,0),(-1,0,0),(1,0,0),(-1,.12,-1),(1,.12,1),(-.5,-.06,-1),(.5,.06,2),(-1.5,.06,1),(1.5,-.06,-1)]):
        d=branches()['BR0']
        d['main'][-1]+=length/1000
        d['termination']['absorber_d_mm']+=diam
        d['termination']['absorber_L_mm']+=branch
        out['S'+str(j)]=d
    return out
def summarize(data):
    for n in sorted(set(k.split('_')[0] for k in data)):
        rows=[v for k,v in data.items() if k.split('_')[0]==n]
        a=np.array([list(r.values()) for r in rows])
        print(n,'mean',a.sum(2).mean(0).round(),'worst',a.sum(2).max(0),'low',a[:,:,[0,1,10,11]].sum(2).mean(0).round(),'caps',(a>=2000).sum((0,2)))
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='report':
        summarize(json.loads(Path(sys.argv[2]).read_text()));sys.exit()
    ds=designs()
    valid=len(sys.argv)>1
    cases={n+'_'+str(w):dict(ds[n],_warp_cents=w) for n in (sys.argv[1:] if valid else list(ds)[1:]) for w in ((-3.5,1,5.5) if valid else (0,-2,2.5,4))}
    out={}
    if not valid:
        out['S0_0']=json.loads((root/'branch_slur.json').read_text())['BR0']
        out.update({k.replace('BR0','S0'):v for k,v in json.loads((root/'branch_shift.json').read_text()).items() if k.startswith('BR0_')})
    with F.Pool(7) as pool:
        for k,v in pool.imap_unordered(glide,cases.items()):
            out[k]=v
            print(json.dumps({k:v},default=float),file=sys.stderr,flush=True)
    print(json.dumps(out,default=float))
