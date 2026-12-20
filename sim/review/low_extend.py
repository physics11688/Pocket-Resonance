from low_pair import *
ds={}
for mm in (12,16):
    a=candidates()['L4_-1']
    a['main'][-1]+=mm*.001
    ds['D'+str(mm)]=a
if __name__=='__main__':
    if 'feel' in sys.argv:print(json.dumps(F.feel_many(ds,7),default=float))
    else:
        keys=[(i,p,r) for i in (0,1) for p,r in grid+[(p,r) for p in (1250,1750,2250) for r in (.68,.72,.76,.8,.84,.88)]]
        run(ds,keys)
