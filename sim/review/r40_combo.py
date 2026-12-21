from r40_slur import *
finalists={n:adjust(5,-.18) for n in 'PQ'}
for n,m in finalists.items():
    m['main'][3]+=.15
    m['main'][10]+=.12 if n=='P' else .06
    m['main'][0]-=.10 if n=='P' else .06
