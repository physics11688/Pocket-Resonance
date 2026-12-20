from r14_length import *
a=json.loads((root/'r14_acoustic.json').read_text())
assert 'C50' in a
m=copy.deepcopy(c)
m['termination']['bleed_d_mm']+=.5
m['termination']['bleed_L_mm']+=8
grid=np.fft.rfftfreq(L.NFFT,1/L.FS);grid[0]=.5
L._Z['R14']=np.fft.irfft(response(grid,m)[0],L.NFFT)[:L.NFFT//2]
if __name__=='__main__':
    with get_context('fork').Pool(6) as pool:
        rows=pool.map(job,[('R14',*k) for k in a['keys']])
        sw=pool.map(loop,[('R14',3,p,r,1) for p in (1950,3150) for r in (.75,.77)])
    data=dict(rows=rows,sweeps=[v['hz'] for v in sw],loud=check(8)[1],dc=run(m,0,7219),geometry={k:m[k] for k in ('model','main','termination','chamber_r_mm')})
    print(data['dc'])
    (root/'r14_plus.json').write_text(json.dumps(data,allow_nan=False))
