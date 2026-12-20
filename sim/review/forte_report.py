"""Compare identical test cases. Nominal row is also used for screening."""
from forte_pair import root,models,json,np
def read(p):
    return json.loads(p.read_text())
if __name__=='__main__':
    baseline=read(root.parent/'results/review_c12_warp.json')['rows']
    for n in ['C11','C12','P2','P5']:
        if n.startswith('C'):
            rows=[baseline[n+'_'+s] for s in ['w+0','w-2','w+4','mc0','mc1','mc2']]
        else:
            rows=list(read(root/(n+'_feel.json')).values())
        print(n,'cap2/4 means, nominal excluded',*[round(np.mean([r[k] for r in rows[1:]])) for k in ('cap2','cap4')])
        print('all six: worst DC, loudness, minimum attacks, 4kPa scores',
            max(r['dc_max'] for r in rows),max(r['loud_max'] for r in rows),
            np.min([r['onset'] for r in rows],axis=0),[r['cap4'] for r in rows])
