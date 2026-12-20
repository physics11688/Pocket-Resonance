from tf_size import *
def evaluate(key):
    a=shrink((.85,.85))
    for field,k in zip(('conn_L_mm','outlet_L_mm'),key):
        a['termination'][field]*=k
    dc,loud=F.static(a,'quiet_%g_%g'%tuple(key))
    return [key,dc,loud,float(np.sqrt(np.mean(abs(ratio(a)-1)**2))),a]
if __name__=='__main__':
    with F.Pool(4) as pool:
        rows=pool.map(evaluate,[(x,y) for x in (.8,.9,1,1.1,1.2,1.25,1.3,1.35,1.4) for y in (.75,.875,1,1.125,1.25)])
    rows.sort(key=lambda row:row[2])
    for row in rows[:6]:print(row[:4],flush=True)
    (root/'tf_quiet.json').write_text(json.dumps([row[:4] for row in rows],allow_nan=False))
