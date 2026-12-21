from r29 import *
if __name__=='__main__':
    modes.update(no_contact=dict(contact=0,damping=0),
                 soft=dict(contact=.1,damping=.05),
                 spring=dict(contact=.5,damping=0),
                 dashpot=dict(contact=0,damping=.25))
    init('F',modelsF['F'])
    L.impulse('trumpet')
    jobs=[(n,*k,m,5) for m in ('no_contact','soft','spring','dashpot') for n in ('trumpet','F')
          for k in [(8,3625,.869),(4,3375,.851),(3,2275,.811)]]
    with get_context('fork').Pool(6) as pool:out=list(zip(jobs,pool.map(trial,jobs)))
    for i in range(0,len(out),3):print(out[i][0][-2],out[i][0][0],[v[:2] for k,v in out[i:i+3]])
    (root/'r29_sensitivity.json').write_text(json.dumps(out))
