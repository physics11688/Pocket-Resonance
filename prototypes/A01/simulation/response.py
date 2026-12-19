"""Approximate damped modal impedance from the 0.85-mm 3D eigenproblem;
Q values are assumptions, not measured. Steady-flow loss is a separate simplified estimate."""
import numpy as np,json
from pathlib import Path
from scipy.signal import find_peaks
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from parallel import geom,rho,c,mu,V_mp
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']='Noto Sans CJK JP'
plt.rcParams['axes.unicode_minus']=False
final=json.loads(Path('final_design.json').read_text())
x=np.array(final['x'])
H,R,Vp,di,Li,do,Lo,V,Mi,Mo=geom(x)
res=json.loads(Path('final_voxel.json').read_text())[-1]
freq=np.array(res['frequency_Hz']); weight=np.array(res['cup_weight'])
C0=V_mp/(rho*c*c)
f=np.arange(100.,801.,.25)
w=2*np.pi*f[:,None]; wn=2*np.pi*freq[None,:]
def zin(Q): return (1j*w/C0*(weight/(wn**2-w**2+1j*w*wn/Q))).sum(axis=1)
z10=zin(10);z20=zin(20)
peaks={}
for q,z in [(10,z10),(20,z20)]:
    pp,_=find_peaks(abs(z),prominence=.1e6)
    peaks[str(q)]=[dict(f_Hz=float(f[i]),Z_MPa_s_m3=float(abs(z[i])/1e6)) for i in pp]
np.savetxt('modal_impedance.csv',np.c_[f,abs(z10),np.angle(z10,deg=True),abs(z20),np.angle(z20,deg=True)],delimiter=',',header='frequency_Hz,abs_Z_Q10_Pa_s_m-3,phase_Q10_deg,abs_Z_Q20_Pa_s_m-3,phase_Q20_deg',comments='')
# estimate pressure drop for each parallel branch, laminar pipe + minor loss K=2 per neck.
def dp_flow(total_L_s):
    qtot=total_L_s*1e-3
    d=np.stack([di,do])*1e-3
    L=np.stack([Li,Lo])*1e-3
    A=np.pi*d*d/4
    al=np.sum(128*mu*L/(np.pi*d**4),axis=0)
    be=np.sum(2*rho/2/A**2,axis=0)
    def q(dp):return 2*dp/(al+np.sqrt(al**2+4*be*dp))
    p=brentq(lambda p:q(p).sum()-qtot,0,100000)
    return dict(flow_L_s=total_L_s,estimated_pressure_drop_Pa=p,branch_flow_L_s=(q(p)*1000).tolist())
summary=dict(peaks=peaks,flow_estimates=[dp_flow(q) for q in [.1,.3,.5]],cavity_cm3=(V*1e6).tolist(),plenum_cm3=Vp*1e6)
Path('response_summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
fig,ax=plt.subplots(2,1,figsize=(9,6),sharex=True,layout='constrained',gridspec_kw={'height_ratios':[2,1]})
for z,q,col in [(z10,10,'#007c83'),(z20,20,'#c37c24')]:
    ax[0].plot(f,abs(z)/1e6,label=f'Q = {q} (仮定)',color=col,lw=2)
    ax[1].plot(f,np.angle(z,deg=True),color=col,lw=1.6)
for a in ax:
    for fn in freq[:3]:a.axvline(fn,color='#6b7280',alpha=.5,ls='--')
    a.grid(alpha=.19)
ax[0].set_title('A01 ｜三次元固有モードに基づく仮想入力インピーダンス',loc='left',fontsize=14,fontweight='bold')
ax[0].set_ylabel('|Z|  [10^6 Pa·s/m^3]')
ax[1].set_ylabel('位相 [°]');ax[1].set_xlabel('周波数 [Hz]')
ax[0].legend(loc='upper right')
ax[0].set_xlim(150,750)
for i,fn in enumerate(freq[:3]):ax[0].annotate(f'{fn:.0f} Hz',(fn,ax[0].get_ylim()[1]*.83),ha='center',fontsize=10,color='#4b5563')
fig.savefig('impedance.png',dpi=170)
