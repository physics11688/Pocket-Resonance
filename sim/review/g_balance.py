from low_pair import *
d=json.load(open('DA23.json'))
def peaks(x):
 a=copy.deepcopy(d)
 a['main'][:14]=(np.array(a['main'][:14])+x).tolist()
 t=np.arange(2,7)*116.5
 f=t[:,None]+np.arange(-22,22,.25)
 z=abs(F.EV.z_of(F._file(a,'gfscan'),f.flatten())).reshape(f.shape)
 return f[np.arange(5),z.argmax(1)]
x=np.zeros(14)
p=peaks(x)
J=np.stack([(peaks(u)-p)/.25 for u in np.eye(14)*.25],1)
from pitch_priority import pitch
from g_feedback import loop
from math import log2

def test(ds,grid):
    with F.Pool(4) as pool:F.L._Z.update(dict(pool.map(prep,ds.items())))
    out={}
    with F.Pool(7) as pool:
        for n in ds:
            hz=pool.map(pitch,[(n,i-2,pm,r) for i in range(2,7) for pm,r in grid],chunksize=1)
            e=[[1200*log2(f/(116.5*i)) if f else None for f in hz[(i-2)*len(grid):(i-1)*len(grid)]] for i in range(2,7)]
            hits=[sum(v is not None and abs(v)<=30 for v in row) for row in e]
            print(n,hits,flush=True)
            out[n]=dict(hits=hits,cents=e)
    return out

if __name__=='__main__':
    models={}
    for k,target in enumerate([[230,343,462,575,691],[230,344,463,577,695],[229,342,462,576,693],[231,343,463,576,690],[230,345,462,575,694]]):
        x=np.zeros(14)
        for _ in range(3):
            x+=np.linalg.pinv(J)@(target-peaks(x))
        a=copy.deepcopy(d)
        a['main'][:14]=(np.array(d['main'][:14])+x.round(3)).tolist()
        models['GB'+str(k)]=a
        print(k,peaks(x.round(3)),min(a['main'][:14]),flush=True)
    grid=[(pm,r) for pm in (2000,3000) for r in (.72,.76,.80,.84)]
    scores=test(models,grid)
    (root/'g_screen.json').write_text(json.dumps(dict(models=models,grid=grid,scores=scores),allow_nan=False))
    # Select before opening the second grid. Prefer balanced pitch coverage.
    def rank(n):
        h=scores[n]['hits']
        return (min(h[2],h[3],h[1]),sum(h),h[4],h[0])
    best=max(models,key=rank)
    old=json.loads((root/'g_feedback.json').read_text())
    control={'DA23':d,'GF1':old['GF1_geometry'],best:models[best]}
    check=[(pm,r) for pm in (1750,2750,3250) for r in (.73,.77,.79,.83)]
    validation=test(control,check)
    with F.Pool(7) as pool:
        rows=pool.map(loop,[(best,*key) for key in old['keys']],chunksize=1)
    result=dict(best=best,grid=check,validation=validation,keys=old['keys'],sweeps=rows)
    (root/'g_check.json').write_text(json.dumps(result,allow_nan=False))
