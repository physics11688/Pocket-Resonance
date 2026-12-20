from r23_check import *
def refine(k):
    n,i,p,r=k
    x=L.simulate(n,116.5*i*r,p,T=1.6)[0][-6615:]
    f0=L.analyse(x,p)[0]
    if not f0:return None
    y=np.abs(np.fft.rfft((x-x.mean())*np.hanning(len(x)),len(x)*8))
    j=round(f0*len(x)*8/L.FS)
    a,b,c=np.log(y[j-1:j+2])
    f=(j+.5*(a-c)/(a-2*b+c))*L.FS/(8*len(x))
    return round(float(1200*np.log2(f/(116.5*i))),3)
if __name__=='__main__':
    data=json.loads((root/'r23_check.json').read_text())
    jobs=[(n,*data['keys'][j]) for n in models23 for j,(_,c) in enumerate(data[n]['rows'][:36]) if c and abs(abs(c)-30)<2]
    for n,m in models23.items():init(n,m)
    with get_context('fork').Pool(6) as pool:rows=list(zip(jobs,pool.map(refine,jobs)))
    print(rows)
    (root/'r23_pitch.json').write_text(json.dumps(rows))
