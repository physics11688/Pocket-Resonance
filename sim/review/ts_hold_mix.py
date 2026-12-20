from ts_hold import *
from transfer_fit import gb
def mix(t):
    name='M'+str(t)
    m=copy.deepcopy(ts)
    m['main'][:14]=((1-t)*np.array(ts['main'][:14])+t*np.array(gb['main'][:14])).tolist()
    return name,scan((name,m))
if __name__=='__main__':
    with F.Pool(6) as pool:
        data=dict(pool.map(mix,[.15,.3,.45,.6,.75,.9]))
    for n,r in data.items():print(n,r['worst'],r['err'])
    (root/'ts_hold_mix.json').write_text(json.dumps(data,allow_nan=False))
