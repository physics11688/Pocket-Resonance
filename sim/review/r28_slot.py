from r28 import *
def check(k):
    n,i,p,r,c=k
    L.LIP={**default,**cases[c]}
    return slot((n,i,p,r))
if __name__=='__main__':
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,8,p,r,c) for n in ('F','trumpet') for c in ('Q4','base','Q6') for p in (3125,3625) for r in (.863,.869)]
    with get_context('fork').Pool(6) as pool:rows=list(zip(jobs,pool.map(check,jobs)))
    print(rows)
    (root/'r28_slot.json').write_text(json.dumps(rows))
