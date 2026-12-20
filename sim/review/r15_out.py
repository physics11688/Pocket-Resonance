from r15_noise import *
model=json.loads((root/'r15_fit.json').read_text())[4]['model']
h=(116.5*np.arange(2,9)[:,None]+np.arange(-12,13,6)).ravel()
z=response(h,model)[0]
def score(delta):
    m=copy.deepcopy(model)
    m['termination']['outlet_L_mm']+=delta
    return [delta,noise(m),float(np.max(abs(response(h,m)[0]/z-1)))]
if __name__=='__main__':
    with get_context('fork').Pool(5) as pool:rows=pool.map(score,range(-18,19,2))
    (root/'r15_out.json').write_text(json.dumps(rows))
    print(sorted(rows,key=lambda r:r[1])[:4])
