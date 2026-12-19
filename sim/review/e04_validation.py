"""E2R distributed-side-cavity and DC-corrected 1D lip screening.
Not a CAD, 3D wave, actual performance, or safety validation.
"""
from pathlib import Path
import json,multiprocessing as mp,argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import e01_low_resistance as E
import e02_retune as R
import resistance_lip_check as L
HERE=E.HERE
D=json.loads((HERE/'e03_robust_results.json').read_text());P=D['main'];X=D['termination']
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    f=np.arange(100.,2000.01,.5);m=E.Model(f,n=140);main=R.main_matrix(m,P)
    data=dict(status='1D estimates only. Physical validation not completed.',distributed={})
    for radius in (12.,16.,20.):
        data['distributed'][str(radius)]=E.report(m,X,'E2',main=main,side_radius_mm=radius)
    # Check distributed branches across mean flow + neck end correction.
    data['distributed_flow_sensitivity']={str((q,c)):E.report(m,X,'E2',q,c,main=main,side_radius_mm=16.) for q,c in [(5e-5,1.),(4e-4,1.),(2e-4,.5),(2e-4,1.5)]}
    z,g=m.eval(X,'E2',main=main,side_radius_mm=16.)
    assert np.all(z.real>0)
    fig,ax=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    ax[0,0].plot(f,abs(m.zt)/1e6,label='Reference trumpet');ax[0,0].plot(f,abs(m.zb)/1e6,label='C02');ax[0,0].plot(f,abs(z)/1e6,label='E2R distributed')
    ax[0,0].set(ylabel='|Z| (MPa s/m³)',xlabel='Frequency (Hz)',xlim=(170,1100),yscale='log');ax[0,0].legend(fontsize=8)
    ax[0,1].plot(f,np.angle(m.zt,deg=True),label='Trumpet');ax[0,1].plot(f,np.angle(z,deg=True),label='E2R');ax[0,1].set(xlim=(170,1100),ylabel='Phase (deg)',xlabel='Frequency (Hz)');ax[0,1].legend()
    ax[1,0].plot(f,E.db(m.gb,m.gt),label='C02');ax[1,0].plot(f,E.db(g,m.gt),label='E2R')
    gg=m.eval(X,'E2',flow=.00005,main=main,side_radius_mm=16.)[1];ax[1,0].plot(f,E.db(gg,m.gt),':',label='E2R low flow')
    ax[1,0].set(xlim=(170,1600),ylabel='Outlet transfer vs trumpet (dB)',xlabel='Frequency (Hz)');ax[1,0].legend(fontsize=8)
    old=json.loads((HERE/'resistance_check.json').read_text())['dc']
    q=np.array([r['flow_Lps'] for r in old])
    ax[1,1].plot(q,[r['nominal']['receiver_to_air_Pa'] for r in old],label='C02-F1 nominal (CAD model)')
    ax[1,1].plot(q,[R.full_dc(P,X,'E2',a*.001) for a in q],label='E2R smooth')
    ax[1,1].plot(q,[R.full_dc(P,X,'E2',a*.001,True) for a in q],':',label='E2R rough/turn scenario')
    ax[1,1].set(xlabel='Mean flow (L/s)',ylabel='Added DC pressure (Pa)');ax[1,1].legend(fontsize=8)
    for a in ax.flat:a.grid(alpha=.25)
    fig.suptitle('E2R reactive attenuation — 1D calculations, not measured')
    fig.savefig(HERE/'e04_validation.png',dpi=145)
    L.prepare()
    ff=np.fft.rfftfreq(L.L.NFFT,1/L.L.FS);ff[0]=.5
    mm=E.Model(ff,n=140);zz,_=mm.eval(X,'E2',main=R.main_matrix(mm,P),side_radius_mm=16.)
    assert np.all(np.isfinite(zz)) and np.all(zz.real>0)
    L.Z['E2R']=np.fft.irfft(zz,L.L.NFFT)[:L.L.NFFT//2]
    L.pt['E2R']=np.asarray([L.R.mp(q)+R.full_dc(P,X,'E2',q) for q in L.qtab])
    jobs=[(n,i,r,p,True) for n in L.Z for i in range(2,9) for r in (.67,.72,.77) for p in (750.,1500.,3000.,6000.)]
    with mp.get_context('fork').Pool(args.workers) as pool:rows=list(pool.imap(L.job,jobs,chunksize=4))
    summary={}
    for n in L.Z:
        sel=[r for r in rows if r['name']==n and r['valid']]
        summary[n]=dict(valid=len(sel),success=sum(r['ok'] for r in sel),partials=[dict(partial=i,valid=sum(r['partial']==i for r in sel),success=sum(r['ok'] and r['partial']==i for r in sel),lowest_tested_success_Pa=min((r['mouth_pressure_Pa'] for r in sel if r['ok'] and r['partial']==i),default=None)) for i in range(2,9)])
    data['lip_summary']=summary;data['lip_rows']=rows
    data['raw_impulse_dc']={n:float(z.sum()) for n,z in L.Z.items()}
    (HERE/'e04_validation.json').write_text(json.dumps(data,indent=1)+'\n')
    print(json.dumps(summary,indent=1),flush=True)
    for r,v in data['distributed'].items():print('radius',r,'worst band',v['band_worst_dB'],'phase',max(abs(p['phase_deg']) for p in v['rows']),'amplitude',[min(p['same_f_ratio'] for p in v['rows']),max(p['same_f_ratio'] for p in v['rows'])],flush=True)
if __name__=='__main__':main()
