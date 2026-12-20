from branch_slur import *
if __name__=='__main__':
    cases={}
    for n in ('BR1','BR12','BR4'):
        d=branches()[n]
        if n=='BR4':
            n='half'
            d['termination']['absorber_d_mm']-=.06
            (root/'half.json').write_text(json.dumps(d,indent=2))
        for w in (0,-2,2.5,4):
            cases[n+'_'+str(w)]=dict(d,_warp_cents=w)
    with F.Pool(7) as pool:print(json.dumps(dict(pool.map(glide,cases.items(),chunksize=1)),default=float))
