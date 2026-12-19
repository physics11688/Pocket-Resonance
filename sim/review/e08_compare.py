"""Plot E-series 1D screening vs prior C02 models, and export comparison."""
import json
import numpy as np
from scipy.signal import find_peaks
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import e05_broadband as B
from pathlib import Path
H=B.HERE;E=B.E;R=B.R
raw=json.loads((H/'e05_broadband_results.json').read_text()); data=json.loads((H/'e03_robust_results.json').read_text())
lips=json.loads((H/'e06_broadband_lips.json').read_text())['summary']; rows=raw['results']
f=np.arange(100.,3400.01,.5);m=E.Model(f,n=140)
p=find_peaks(abs(m.zt))[0];i=[p[np.argmin(abs(f[p]-t))] for t in E.TARGET]
x=m.zb[i]/m.zt[i]
def summary(z,rep,dc,stress,vol,lip):
    return dict(dc_Pa=dc,stress_dc_Pa=stress,main_termination_cc=vol,
                same_f_ratio_min=float(min(a['same_f_ratio'] for a in rep['rows'])),same_f_ratio_max=float(max(a['same_f_ratio'] for a in rep['rows'])),
                max_phase_deg=float(max(abs(a['phase_deg']) for a in rep['rows'])),band_worst_dB=rep['band_worst_dB'],
                transfer_dB=[a['transfer_dB'] for a in rep['rows']],lip=lip)
base=dict(dc_Pa=float(E.O.dc_drop(E.X)),main_termination_cc=float(np.sum(np.pi*E.O.profile(E.X)[0]**2*E.O.profile(E.X)[1])*1e6+np.pi*.021**2*.072*1e6+np.pi*(E.X[-2]*.0005)**2*E.X[-1]*.001*1e6+7*np.pi*.00125**2*.0025*1e6),
          same_f_ratio_min=float(abs(x).min()),same_f_ratio_max=float(abs(x).max()),max_phase_deg=float(abs(np.angle(x,deg=True)).max()),
          band_worst_dB=float(E.db(m.gb,m.gt)[(f>=170)&(f<=1600)].max()),transfer_dB=E.db(m.gb[i],m.gt[i]).tolist(),lip=lips['C02'])
comp={'C02':base}
z0,g0=m.eval(data['termination'],'E2',main=R.main_matrix(m,data['main']),side_radius_mm=16.)
rep=E.report(m,data['termination'],'E2',main=R.main_matrix(m,data['main']),side_radius_mm=16.)
comp['E2R']=summary(z0,rep,data['dc_Pa'],data['stress_dc_Pa'],data['main_cc']+data['termination_cc'],lips['E2R'])
fig,ax=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
ax[0,0].plot(f,abs(m.zt)/1e6,c='k',alpha=.7,label='Trumpet')
ax[0,0].plot(f,abs(m.zb)/1e6,c='#9a9695',label='C02')
ax[0,1].plot(f,np.angle(m.zt,deg=True),c='k',alpha=.7,label='Trumpet')
ax[0,1].plot(f,np.angle(m.zb,deg=True),c='#9a9695',label='C02')
ax[1,0].plot(f,E.db(m.gb,m.gt),c='#9a9695',label='C02')
old=json.loads((H/'resistance_check.json').read_text())['dc']; q=np.array([r['flow_Lps'] for r in old])
ax[1,1].plot(q,[r['nominal']['receiver_to_air_Pa'] for r in old],c='#9a9695',label='C02-F1 CAD model')
for a,c in zip(rows,['#167b87','#ab6b23']):
    n=f"E2B-{a['weight']}";p=a['main'];z,g=m.eval(raw['termination'],'E2',main=B.matrix(m,p),side_radius_mm=16.)
    rep=E.report(m,raw['termination'],'E2',main=B.matrix(m,p),side_radius_mm=16.)
    comp[n]=summary(z,rep,a['dc_Pa'],a['stress_dc_Pa'],a['main_cc']+a['termination_cc'],lips[n])
    ax[0,0].plot(f,abs(z)/1e6,c=c,label=n);ax[0,1].plot(f,np.angle(z,deg=True),c=c,label=n)
    ax[1,0].plot(f,E.db(g,m.gt),c=c,label=n);ax[1,1].plot(q,[B.dc(p,a*.001) for a in q],c=c,label=n)
ax[0,0].set(xlim=(170,1100),yscale='log',ylabel='|Z| (MPa s/m³)',xlabel='Frequency (Hz)')
ax[0,1].set(xlim=(170,1100),ylabel='Phase (deg)',xlabel='Frequency (Hz)')
ax[1,0].set(xlim=(170,1600),ylabel='Outlet transfer (dB vs trumpet)',xlabel='Frequency (Hz)')
ax[1,1].set(xlabel='Flow (L/s)',ylabel='Device DC pressure (Pa)')
for a in ax.flat:a.grid(alpha=.25);a.legend(fontsize=8)
fig.suptitle('E-series resistance/feedback trade-offs — 1D predictions, not measured')
fig.savefig(H/'e08_compare.png',dpi=145)
(H/'e08_compare.json').write_text(json.dumps(dict(status='1D screening only',comparison=comp),indent=2)+'\n')
for n,v in comp.items():print(n,v['dc_Pa'],v['main_termination_cc'],v['max_phase_deg'],v['same_f_ratio_min'],v['same_f_ratio_max'],v['band_worst_dB'],v['lip']['success'],v['lip']['valid'])
