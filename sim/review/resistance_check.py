"""C02-F1 resistance audit: mean-flow pressure loss vs complex acoustic load.
All results are engineering estimates, NOT measured or safety/comfort limits.
Run from repo root: python sim/review/resistance_check.py
"""
from pathlib import Path
import sys, json, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'sim'))
import acoustics as A
import opt_v02_bore as O
import c02_geometry as G

RHO, ETA=A.RHO,A.ETA
FLOWS=np.array([.025,.05,.075,.1,.15,.2,.25,.3,.4,.5])*1e-3
# Illustrative sensitivity scenarios, NOT validated uncertainty bounds.
SCENARIOS={
    'bare_smooth':dict(foam=0.,rough=0.,curved_factor=1.,junction_K=0.),
    'foam1':dict(foam=1e6,rough=0.,curved_factor=1.,junction_K=0.),
    'nominal':dict(foam=2e6,rough=0.,curved_factor=1.,junction_K=0.),
    'foam4':dict(foam=4e6,rough=0.,curved_factor=1.,junction_K=0.),
    'rough_turns':dict(foam=2e6,rough=.1e-3,curved_factor=2.,junction_K=1.5),
}
# Equal-area teardrop: hydraulic diameter 4A/P (not exact laminar shape factor).
poly=G.teardrop(1.,1.,512)
poly_per=np.linalg.norm(poly-np.roll(poly,1,axis=0),axis=1).sum()
HYD=2*np.pi/poly_per
def friction(q,r,dl,rough=0.,hyd=1.,factor=1.):
    r,dl=np.asarray(r),np.asarray(dl)
    if q==0:return 0.
    v=q/(np.pi*r*r)
    d=2*r*hyd
    re=RHO*abs(v)*d/ETA
    f=O._darcy(re,rough/d)
    return float(np.sum(f*dl/d*RHO*v*v/2)*factor)
def kinetic(q,area):return .5*RHO*(q/area)**2
def taper(r0,r1,length,n=200):
    return np.linspace(r0,r1,n,endpoint=False)+(r1-r0)/2/n,np.full(n,length/n)
def path_segments(path,r):
    return .5*(r[1:]+r[:-1])*1e-3,np.linalg.norm(np.diff(path,axis=0),axis=1)*1e-3

MR,ML=path_segments(G.MAIN,G.MR)
BR,BL=path_segments(G.BLEED,np.full(len(G.BLEED),G.BR))
# Repaired vertical path from nominal bleed terminal to floor only; extension
# beneath end overlaps existing channel. Approximate effective path length.
PORT_AREA=18.739375e-6
PORT_L=(G.ZF-G.BEND[2])*1e-3
PORT_R=np.sqrt(PORT_AREA/np.pi)
N_HOLE=G.P['n_hole']; HOLE_R=G.P['hole_d']*.0005
HOLE_L=.0045 # C02 lid remaining length after 6 mm pocket
def device(q,foam=2e6,rough=0.,curved_factor=1.,junction_K=0.):
    main=friction(q,MR,ML,rough,HYD,curved_factor)
    bleed=friction(q,BR,BL,rough,HYD,curved_factor)
    port=friction(q,PORT_R,PORT_L,rough)
    # Exhaust into chamber; contraction + sharp turn are unmeasured extras.
    jet=kinetic(q,PORT_AREA)
    junction=junction_K*jet
    lid=friction(q/N_HOLE,HOLE_R,HOLE_L,rough)+kinetic(q/N_HOLE,np.pi*HOLE_R**2)
    return dict(main=main,bleed=bleed,port=port,jet=jet,junction=junction,lid=lid,foam=foam*q)
def trumpet(q):
    # Same approximate open-valve trumpet geometry as acoustics.trumpet,
    # smooth, no measured valve/bend/minor losses. Exit kinetic energy.
    r,dl=taper(.0046,.00585,.24)
    lead=friction(q,r,dl)
    slide=friction(q,.00585,.62)
    lb,r0,r1,eps=.47,.00585,.061,.75
    x0=lb/((r1/r0)**(1/eps)-1)
    x=(np.arange(300)+.5)/300*lb
    bell=friction(q,r1*x0**eps/(x0+lb-x)**eps,lb/300)
    return lead+slide+bell+kinetic(q,np.pi*r1*r1)
def mp(q):
    # Common MP: same nominal geometry; estimated friction only (no
    # contraction/expansion losses, no lips). Report receiver separately.
    s=A.MP_GENERIC
    r1,dl1=taper(s['cup_r'],s['throat_r'],s['cone_L'])
    r2,dl2=taper(s['throat_r'],s['bb_exit_r'],s['bb_L'])
    return (friction(q,s['cup_r'],s['cup_L'])+friction(q,r1,dl1)+
            friction(q,s['throat_r'],s['throat_L'])+friction(q,r2,dl2))
def total(q,scenario):return sum(device(q,**SCENARIOS[scenario]).values())
def slope(fun,q):
    h=max(1e-9,q/1e3)
    return (fun(q+h)-fun(q-h))/(2*h)
def acoustics():
    d=np.genfromtxt(HERE/'c02_3d_portfix.csv',delimiter=',',names=True)
    f=d['Hz']; zd=d['Z_Re']+1j*d['Z_Im']
    w=2*np.pi*f; t,z,_=A.trumpet(w); zt,_=A.zin_and_uout(t,z)
    # Peak alignment does not substitute for same-frequency comparison.
    def peak(z,t):
        ok=np.where(abs(1200*np.log2(f/t))<=100)[0]
        return ok[np.argmax(abs(z[ok]))]
    def interp(z,fr):return np.interp(fr,f,z.real)+1j*np.interp(fr,f,z.imag)
    result=[]
    for i,tgt in enumerate(116.5*np.arange(2,9)):
        it,id_=peak(zt,tgt),peak(zd,tgt)
        t,d0=f[it],f[id_]
        d=zd[it]; ref=zt[it]
        off=np.array([-50,-25,0,25,50])
        fr=t*2**(off/1200); fd=d0*2**(off/1200)
        a,b=interp(zt,fr),interp(zd,fd)
        same_a,same_b=interp(zt,fr),interp(zd,fr)
        result.append(dict(partial=i+2,trumpet_peak_Hz=float(t),device_peak_Hz=float(d0),
            ratio_at_own_peaks=float(abs(zd[id_])/abs(ref)),
            ratio_at_trumpet_peak=float(abs(d)/abs(ref)),
            phase_difference_deg_at_trumpet_peak=float(np.angle(d/ref,deg=True)),
            real_ratio_at_trumpet_peak=float(d.real/ref.real),
            trumpet_pressure_rms_Pa_at_0p01Lps=float(abs(ref)*1e-5),
            device_pressure_rms_Pa_at_0p01Lps=float(abs(d)*1e-5),
            detune_cents=off.tolist(),
            aligned_ratio=(abs(b)/abs(a)).tolist(),
            aligned_phase_difference_deg=np.angle(b/a,deg=True).tolist(),
            same_frequency_ratio=(abs(same_b)/abs(same_a)).tolist(),
            same_frequency_phase_difference_deg=np.angle(same_b/same_a,deg=True).tolist()))
    return result,f,zd,zt

def main():
    # Regression checks against analytical circular Poiseuille and passive loss.
    q=1e-7;r=.003;l=.2
    expected=8*ETA*l*q/(np.pi*r**4)
    assert abs(friction(q,r,l)/expected-1)<.001
    assert total(0,'nominal')==0
    rows=[]
    for q in FLOWS:
        rec=dict(flow_Lps=float(q*1e3),trumpet_receiver_to_air_Pa=trumpet(q),mp_friction_Pa=mp(q))
        for s in SCENARIOS:
            parts=device(q,**SCENARIOS[s]); p=sum(parts.values())
            rec[s]=dict(receiver_to_air_Pa=p,with_mp_friction_Pa=p+mp(q),
                        differential_resistance_MPa_s_m3=slope(lambda x:total(x,s),q)/1e6,
                        components_Pa=parts)
        rows.append(rec)
    for s in SCENARIOS:
        assert all(a[s]['receiver_to_air_Pa']<b[s]['receiver_to_air_Pa'] for a,b in zip(rows,rows[1:]))
    ac,f,zd,zt=acoustics()
    assert np.min(zd.real)>0 and np.min(zt.real)>0
    data=dict(status='engineering estimates only; physical resistance and playing validation REQUIRED; not a comfort/safety claim',
              geometry=dict(main_path_mm=float(ML.sum()*1000),bleed_path_mm=float(BL.sum()*1000),
                            hydraulic_ratio=float(HYD),repaired_port_mm2=PORT_AREA*1e6,port_length_mm=float(PORT_L*1000)),
              scenarios=SCENARIOS,dc=rows,ac=ac)
    (HERE/'resistance_check.json').write_text(json.dumps(data,indent=2)+'\n')
    with (HERE/'resistance_check.csv').open('w',newline='') as fp:
        writer=csv.writer(fp);writer.writerow(['flow_Lps','trumpet_device_only_Pa','MP_friction_Pa']+[s+'_device_only_Pa' for s in SCENARIOS])
        for r in rows:writer.writerow([r['flow_Lps'],r['trumpet_receiver_to_air_Pa'],r['mp_friction_Pa']]+[r[s]['receiver_to_air_Pa'] for s in SCENARIOS])
    fig,ax=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
    q=FLOWS*1e3
    ax[0,0].plot(q,[r['trumpet_receiver_to_air_Pa'] for r in rows],'k-o',ms=3,label='Trumpet model, MP excluded')
    for s in SCENARIOS:
        ax[0,0].plot(q,[r[s]['receiver_to_air_Pa'] for r in rows],'-o',ms=3,label=s)
    ax[0,0].set(xlabel='Mean flow (L/s)',ylabel='Mean pressure drop (Pa)');ax[0,0].legend(fontsize=7)
    r=rows[5]
    parts=r['nominal']['components_Pa']
    ax[0,1].bar(parts.keys(),parts.values(),color='#427ca5')
    ax[0,1].set(ylabel='Pressure drop (Pa)',title='C02-F1 nominal at 0.2 L/s');ax[0,1].tick_params(axis='x',rotation=30)
    ax[1,0].plot(f,abs(zt)/1e6,label='Trumpet model');ax[1,0].plot(f,abs(zd)/1e6,label='C02-F1 3D')
    ax[1,0].set(xlabel='Frequency (Hz)',ylabel='|Z| (MPa s/m³)',yscale='log');ax[1,0].legend()
    ax[1,1].plot(f,np.angle(zt,deg=True),label='Trumpet model');ax[1,1].plot(f,np.angle(zd,deg=True),label='C02-F1 3D')
    ax[1,1].set(xlabel='Frequency (Hz)',ylabel='Phase (deg)');ax[1,1].legend()
    for a in ax.flat:a.grid(alpha=.2)
    fig.suptitle('Resistance audit — calculations, NOT playing tests')
    fig.savefig(HERE/'resistance_check.png',dpi=145)
    print('0.2L/s:',json.dumps(r,indent=2))
    for r in ac:print('AC',r['partial'],r['ratio_at_trumpet_peak'],r['phase_difference_deg_at_trumpet_peak'])
if __name__=='__main__':main()
