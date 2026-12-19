"""Independent frequency-domain audit of v0.1 (not a replacement simulator).

Run from any cwd: python sim/review/physics_review.py
All acoustic impedances are p/U in Pa s/m^3, convention exp(+j wt).
Sources: Stinson 1991 (Zwikker-Kosten circular-tube functions);
Silva et al. 2009 Eq. 15, Table 1 (radiation reflection); Churchill 1977
(all-regime Darcy friction factor). See docs/physics-review-01.md.
"""
from pathlib import Path
import json, sys
import numpy as np
from scipy.special import jve
from scipy.signal import find_peaks
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "sim"))
import acoustics as original
original.RADIATION = "legacy"  # keep this audit's "legacy" baseline = v0.1 model (Claude, 2026-12-20)

RHO, C, ETA = original.RHO, original.C, original.ETA
GAMMA, PR = 1.4, 0.71  # dry-air approximations; same rho/c/eta as v0.1
FREQ = np.arange(100., 1050.01, .25)
TARGET = 116.5*np.arange(2, 9)
D = json.loads((ROOT/"cad/stl/design.json").read_text())["params"]
P = dict(bore_d=D["bore_d"]*1e-3, L=D["L_acoustic"]*1e-3,
         bleed_d=D["bleed_d"]*1e-3, bleed_L=D["bleed_L"]*1e-3,
         U0=2e-4, ch_d=2*D["cav_r"]*1e-3, ch_L=.072,
         out_d=.0025, out_L=.0025, n_out=7, R_out=2e6,
         end_d=D["end_d"]*1e-3, end_taper=D["end_taper"]*1e-3,
         end_L=D["end_L"]*1e-3)

def thermoviscous(w, a):
    """Circular tube, rigid wall, no mean flow, isothermal acoustic wall."""
    qv = a*np.sqrt(-1j*w*RHO/ETA)
    qt = qv*np.sqrt(PR)
    def f(q):
        return 2*jve(1,q)/(q*jve(0,q))
    reff = RHO/(1-f(qv))
    ceff = (1+(GAMMA-1)*f(qt))/(RHO*C*C)
    zc = np.sqrt(reff/ceff)/(np.pi*a*a)
    prop = 1j*w*np.sqrt(reff*ceff)
    return zc, prop

def radiation(w,a,flanged=False):
    """Silva et al. Eq. 15, conjugated for exp(+j wt). Single circular end."""
    beta, eta = (1., .8216) if flanged else (.5,.6133)
    alpha, exponent = eta/beta, 2*eta*eta/beta
    ka = w*a/C
    reflection = -(1+1j*ka/alpha)**(-exponent)
    return RHO*C/(np.pi*a*a)*(1+reflection)/(1-reflection)

def darcy(Re, rough_rel):
    """Churchill all-regime Darcy factor (8 times paper's f)."""
    if Re <= 0 or rough_rel < 0:
        raise ValueError("Re > 0 and relative roughness >= 0 required")
    a = (2.457*np.log(1/((7/Re)**.9+.27*rough_rel)))**16
    b = (37530/Re)**16
    return 8*((8/Re)**12+(a+b)**(-1.5))**(1/12)

def pipe_drop(q,d,length,k=0.,rough=0.):
    """Steady-flow Darcy-Weisbach + local loss K; smooth straight approximation."""
    if q < 0 or min(d,length) <= 0:
        raise ValueError("positive dimensions and nonnegative flow required")
    if q == 0:
        return 0.
    a = np.pi*d*d/4
    v = q/a
    re = RHO*v*d/ETA
    return float((darcy(re,rough/d)*length/d+k)*RHO*v*v/2)

def re_number(q,d):
    return float(4*RHO*q/(np.pi*ETA*d))

def dc_v01(q,p=P,rough=0.):
    """Add main bore, bleed, local loss at bleed and exhaust, and assumed foam R.
    Excludes MP, bends, chamber contractions, compressibility and jet noise.
    """
    d = pipe_drop(q,p["bore_d"],p["L"],rough=rough)
    d += pipe_drop(q,p["end_d"],p["end_L"],rough=rough)
    bleed = pipe_drop(q,p["bleed_d"],p["bleed_L"],k=1,rough=rough)
    holes = pipe_drop(q/p["n_out"],p["out_d"],p["out_L"],k=1,rough=rough)
    foam = p["R_out"]*q
    return dict(main_pa=d,bleed_pa=bleed,holes_pa=holes,foam_pa=foam,
                total_pa=d+bleed+holes+foam,bleed_Re=re_number(q,p["bleed_d"]))

def dc_a01(q,rough=0.):
    """Same rho, viscosity and Darcy model; K=2 per neck as in A01 baseline."""
    x=json.loads((ROOT/"prototypes/A01/simulation/final_design.json").read_text())["x"]
    di,li,do,lo=[np.asarray(x[i:i+3])*1e-3 for i in (5,8,11,14)]
    def branch_drop(qb,i):
        return pipe_drop(qb,di[i],li[i],k=2,rough=rough)+pipe_drop(qb,do[i],lo[i],k=2,rough=rough)
    def branches(dp):
        # Allow individual branch flows up to total; extend upper bound as needed.
        out=[]
        for i in range(3):
            hi=q
            while branch_drop(hi,i)<dp: hi*=2
            out.append(brentq(lambda qb:branch_drop(qb,i)-dp,0.,hi,xtol=1e-15))
        return np.array(out)
    if q==0: return 0.,[0.,0.,0.]
    hi=min(branch_drop(q,i) for i in range(3))
    dp=brentq(lambda z:branches(z).sum()-q,0,hi,xtol=1e-8)
    return float(dp),(branches(dp)*1000).tolist()

def extra_bleed_resistance(p,rough=0.):
    """Sensitivity only: incremental DC wall friction minus Poiseuille.
    Not a validated AC turbulent-flow loss model; avoids simply double-counting
    the Poiseuille component already included in a no-flow thermoviscous tube.
    """
    q=p["U0"]
    h=q*1e-3
    deriv=(pipe_drop(q+h,p["bleed_d"],p["bleed_L"],rough=rough)-
           pipe_drop(q-h,p["bleed_d"],p["bleed_L"],rough=rough))/(2*h)
    poiseuille=128*ETA*p["bleed_L"]/(np.pi*p["bleed_d"]**4)
    return max(0.,deriv-poiseuille)

def network(f,loss="legacy",rad="legacy",p=P,extra_r=False,reference=None):
    """Independent vectorised implementation of original network topology.
    rad variants affect all ends, including reference bell (still a cylinder approximation).
    Returns (trumpet Z, trumpet Uout/pin, device Z, device Uout/pin).
    """
    w=2*np.pi*np.asarray(f,dtype=float)
    if np.any(w<=0): raise ValueError("positive frequencies required")
    nt=len(w)
    def ident(): return np.broadcast_to(np.eye(2,dtype=complex),(nt,2,2)).copy()
    def cyl(a,L):
        z,g=original._lossy(w,a) if loss=="legacy" else thermoviscous(w,a)
        ch,sh=np.cosh(g*L),np.sinh(g*L)
        t=ident(); t[:,0,0]=t[:,1,1]=ch
        t[:,0,1]=z*sh; t[:,1,0]=sh/z
        return t
    def cone(a,b,L,n=None):
        n=n or max(2,int(L/.001))
        t=ident()
        for i in range(n): t=t@cyl(a+(b-a)*(i+.5)/n,L/n)
        return t
    def series(r):
        t=ident();t[:,0,1]=r;return t
    def at_end(t,z):
        den=t[:,0,0]*z+t[:,0,1]
        return den/(t[:,1,0]*z+t[:,1,1]),1/den
    def zr(a):
        if rad=="legacy": return original.z_rad(w,a)
        return radiation(w,a,rad=="flanged")
    mp=cyl(.0082,.0033)@cone(.0082,.001825,.006)@cyl(.001825,.007)@cone(.001825,.0044,.06)
    if reference is None:
        tr=mp@cone(.0046,.00585,.24)@cyl(.00585,.62)
        lb,r0,r1,eps=.47,.00585,.061,.75
        x0=lb/((r1/r0)**(1/eps)-1)
        b=r1*x0**eps
        for i in range(300):
            a=b/(x0+lb-(i+.5)*lb/300)**eps
            tr=tr@cyl(a,lb/300)
        zt,ut=at_end(tr,zr(r1))
    else:
        zt,ut=reference
    a,ab,ao,ach=(p[k]/2 for k in ("bore_d","bleed_d","out_d","ch_d"))
    main=mp@cone(.0044,a,.010)@cyl(a,p["L"])@cone(a,p["end_d"]/2,p["end_taper"])@cyl(p["end_d"]/2,p["end_L"])
    hole=cyl(ao,p["out_L"]+.6*ao)@series(p["R_out"]*p["n_out"])
    zh,uh=at_end(hole,zr(ao))
    zout=zh/p["n_out"]
    zch,uch=at_end(cyl(ach,p["ch_L"]),zout)
    rjet=RHO*p["U0"]/(np.pi*ab*ab)**2
    r_extra=extra_bleed_resistance(p) if extra_r else 0
    zb,ub=at_end(cyl(ab,p["bleed_L"]+.6*ab)@series(rjet+r_extra),zch)
    zd,ud=at_end(main,zb)
    # Cascade pressures/flows through bleed->chamber->parallel holes.
    urad=ud*zb*ub*zch*uch*zout*uh*p["n_out"]
    return zt,ut,zd,urad

def observed_peaks(f,z):
    """One distinct local peak per nonoverlapping harmonic interval.
    The half-power bandwidth is a |Z|-curve metric, not a full pole fit.
    """
    m=np.abs(z)
    peaks,_=find_peaks(m)
    out=[]
    for t in TARGET:
        inside=peaks[(f[peaks]>=t-58.25)&(f[peaks]<t+58.25)]
        if not len(inside):
            out.append(None);continue
        i=inside[np.argmin(abs(f[inside]-t))]
        threshold=m[i]/np.sqrt(2)
        j=i
        while j>0 and m[j]>threshold:j-=1
        k=i
        while k<len(m)-1 and m[k]>threshold:k+=1
        q=None
        if j<i and k>i and m[j]<=threshold and m[k]<=threshold:
            left=float(np.interp(threshold,m[j:j+2],f[j:j+2]))
            right=float(np.interp(threshold,m[k-1:k+1][::-1],f[k-1:k+1][::-1]))
            if right>left:q=float(f[i]/(right-left))
        out.append(dict(f_hz=float(f[i]),cents=float(1200*np.log2(f[i]/t)),
                        z_MPa_s_m3=float(m[i]/1e6),q_3dB=q))
    return out

def db(x):
    return 20*np.log10(np.maximum(abs(x),1e-300))

def peak_report(f,zt,ut,zd,ud):
    peaks_t,peaks_d=observed_peaks(f,zt),observed_peaks(f,zd)
    rows=[]
    for target,t,d in zip(TARGET,peaks_t,peaks_d):
        i=int(np.argmin(abs(f-target)))
        rows.append(dict(target_Hz=float(target),trumpet=t,device=d,
                         relative_peak_z=None if t is None or d is None else d["z_MPa_s_m3"]/t["z_MPa_s_m3"],
                         phase_device_at_target_deg=float(np.angle(zd[i],deg=True)),
                         relative_outlet_transfer_same_pressure_dB=float(db(ud[i]/ut[i])),
                         relative_outlet_transfer_same_acoustic_flow_dB=float(db((ud[i]*zd[i])/(ut[i]*zt[i])))))
    return rows

def checks():
    # Verify replicated baseline against the existing scalar implementation.
    f=np.array([233.,349.5,466.,699.,932.])
    tr,tu,d,u=network(f)
    for i,w in enumerate(2*np.pi*f):
        a,b,_=original.trumpet(w)
        t0,tu0=original.zin_and_uout(a,b)
        d0,u0=original.device(w,P)
        np.testing.assert_allclose([tr[i],tu[i],d[i],u[i]],[t0,tu0,d0,u0],rtol=2e-11,atol=1e-14)
    # Passivity and correct low-ka end condition.
    for a in [.00125,.00475,.061]:
        z,g=thermoviscous(2*np.pi*f,a)
        assert np.all(z.real>0) and np.all(g.real>0)
        for flanged in (False,True):
            ka=1e-4
            zn=radiation(ka*C/a,a,flanged)/(RHO*C/(np.pi*a*a))
            np.testing.assert_allclose([zn.real/ka**2,zn.imag/ka],[.5 if flanged else .25,.8216 if flanged else .6133],rtol=1e-5)
    # Darcy implementation agrees with laminar relation and conserved flow.
    np.testing.assert_allclose(darcy(100.,0),64/100,rtol=1e-10)
    q=.0002
    _,branches=dc_a01(q)
    np.testing.assert_allclose(sum(branches),q*1000,rtol=1e-7)
    return "PASS: scalar baseline equality, passive tube, low-ka radiation limits, laminar Darcy, parallel-flow conservation"

def main():
    result={"status":"calculation only; no physical measurements",
            "checks":checks(),"numpy":np.__version__,
            "air":{"rho":RHO,"c":C,"eta":ETA,"gamma":GAMMA,"Pr":PR},
            "flow":[],"thermoviscous_error":[],"cases":{}}
    for q_lps in [.05,.1,.2,.3,.4,.5]:
        q=q_lps*.001
        old=original.dc_backpressure(dict(P,U0=q))+P["R_out"]*q
        variants={}
        for rough_um in [0,30,100]:
            v=dc_v01(q,rough=rough_um*1e-6);a,branch=dc_a01(q,rough_um*1e-6)
            variants[str(rough_um)]={"closed_pipe":v,"A01_Pa":a,"A01_branch_Lps":branch}
        result["flow"].append(dict(flow_Lps=q_lps,legacy_v01_Pa=float(old),roughness_um=variants))
    for d in [2.5,3.,9.5]:
        w=2*np.pi*TARGET
        oldz,oldg=original._lossy(w,d*.0005);z,g=thermoviscous(w,d*.0005)
        result["thermoviscous_error"].append(dict(diameter_mm=d,
            max_attenuation_rel_error_pct=float(100*np.max(abs(oldg.real/g.real-1))),
            max_wavenumber_rel_error_pct=float(100*np.max(abs(oldg.imag/g.imag-1))),
            max_Zc_rel_error_pct=float(100*np.max(abs(oldz/z-1)))))
    cases=[
      ("legacy", "legacy","legacy",P,False),
      ("bessel_only","bessel","legacy",P,False),
      ("corrected_unflanged","bessel","unflanged",P,False),
      ("corrected_flanged","bessel","flanged",P,False),
      ("unflanged_no_foam","bessel","unflanged",dict(P,R_out=0),False),
      ("unflanged_double_foam","bessel","unflanged",dict(P,R_out=4e6),False),
      ("unflanged_high_flow","bessel","unflanged",dict(P,U0=4e-4),False),
      ("unflanged_excess_DC_friction_sensitivity","bessel","unflanged",P,True),
    ]
    arrays={}
    refs={}
    for name,loss,rad,p,extra in cases:
        arr=network(FREQ,loss,rad,p,extra,reference=refs.get((loss,rad)))
        refs[(loss,rad)] = arr[:2]
        assert all(np.all(np.isfinite(a)) for a in arr)
        assert np.all(arr[0].real>0) and np.all(arr[2].real>0)
        result["cases"][name]={"rows":peak_report(FREQ,*arr),
                               "extra_bleed_resistance":extra_bleed_resistance(p) if extra else 0,
                               "parameters":{"foam_R":p["R_out"],"mean_flow_Lps":p["U0"]*1000}}
        arrays[name]=arr
    out=Path(__file__).parent
    (out/"physics_review_results.json").write_text(json.dumps(result,indent=2)+"\n")
    fig,ax=plt.subplots(2,2,figsize=(11,7),layout="constrained")
    ax[0,0].plot(FREQ,abs(arrays["corrected_unflanged"][0])/1e6,label="reference trumpet",color="0.5")
    for name,color in [("legacy","#64748b"),("corrected_unflanged","#007c83"),("unflanged_no_foam","#cf7c20"),("unflanged_excess_DC_friction_sensitivity","#a2375e")]:
        tr,tu,z,u=arrays[name]
        ax[0,0].plot(FREQ,abs(z)/1e6,label=name,color=color)
        ax[0,1].plot(FREQ,np.angle(z,deg=True),label=name,color=color)
        ax[1,0].plot(FREQ,db(u/tu),label=name,color=color)
    ax[0,0].set(ylabel="|Z| [MPa s/m³]",title="Input impedance (linear 1D)")
    ax[0,0].legend(fontsize=7)
    ax[0,1].set(ylabel="Phase [deg]",title="Input impedance phase")
    ax[1,0].set(ylabel="Relative transfer [dB]",xlabel="Frequency [Hz]",title="Outlet transfer, equal input pressure (not SPL measurement)")
    q=np.array([r["flow_Lps"] for r in result["flow"]])
    for rough,ls in [("0","-"),("30","--"),("100",":")]:
        ax[1,1].plot(q,[r["roughness_um"][rough]["closed_pipe"]["total_pa"] for r in result["flow"]],color="#a2375e",ls=ls,label=f"closed pipe {rough} µm")
        ax[1,1].plot(q,[r["roughness_um"][rough]["A01_Pa"] for r in result["flow"]],color="#007c83",ls=ls,label=f"A01 {rough} µm")
    ax[1,1].plot(q,[r["legacy_v01_Pa"] for r in result["flow"]],color="0.4",ls="-.",label="closed pipe legacy")
    ax[1,1].set(xlabel="Mean flow [L/s]",ylabel="Estimated extra drop [Pa]",title="Smooth/rough straight-pipe sensitivity")
    ax[1,1].legend(fontsize=7,ncol=2)
    for a in ax.flat:a.grid(alpha=.2)
    fig.savefig(out/"physics_review.png",dpi=145)
    print(result["checks"])
    print("0.2 L/s:",json.dumps(result["flow"][2],indent=2))
    for name,value in result["cases"].items():
        rows=value["rows"]
        print(name,"cents", [round(r["device"]["cents"],1) if r["device"] else None for r in rows],
              "Z/M", [round(r["relative_peak_z"],2) if r["relative_peak_z"] else None for r in rows],
              "outlet dB, equal pressure",[round(r["relative_outlet_transfer_same_pressure_dB"],1) for r in rows])
if __name__=="__main__": main()
