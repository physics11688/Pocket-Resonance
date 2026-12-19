"""C02 independent straight-tube screening before folded CAD is available.

Same six radii and lengths as Claude's optimisation; evaluate independent
thermoviscous/radiation formulas, axial flow loss and ideal transverse cutoff.
No 3D folded geometry yet, no prediction of jet noise or physical SPL.
"""
import json
from pathlib import Path
import numpy as np
from scipy.special import jnp_zeros
import physics_review as pr
import opt_v02_bore as O
import acoustics as A

ROOT=Path(__file__).resolve().parents[2]
x=np.asarray(json.loads((ROOT/"sim/results/v02_bore.json").read_text())["x"])
f=pr.FREQ;w=2*np.pi*f
rs,dl=O.profile(x)
db,lb=x[-2:]*1e-3
P=dict(pr.P,bleed_d=db,bleed_L=lb)

def c02(f,loss="legacy",rad="legacy",p=P):
    w=2*np.pi*f
    shape=(len(f),2,2)
    def ident():return np.broadcast_to(np.eye(2, dtype=complex),shape).copy()
    def cyl(a,L):
        z,g=A._lossy(w,a) if loss=="legacy" else pr.thermoviscous(w,a)
        ch,sh=np.cosh(g*L),np.sinh(g*L)
        t=ident(); t[:,0,0]=t[:,1,1]=ch;t[:,0,1]=z*sh;t[:,1,0]=sh/z
        return t
    def cone(a,b,L,n=None):
        n=n or max(2,int(L/.001))
        t=ident()
        for i in range(n):t=t@cyl(a+(b-a)*(i+.5)/n,L/n)
        return t
    def series(r):
        t=ident();t[:,0,1]=r;return t
    def at_end(t,z):
        den=t[:,0,0]*z+t[:,0,1]
        return den/(t[:,1,0]*z+t[:,1,1]),1/den
    def zr(a):
        return A.z_rad(w,a) if rad=="legacy" else pr.radiation(w,a,rad=="flanged")
    T=cyl(.0082,.0033)@cone(.0082,.001825,.006)@cyl(.001825,.007)@cone(.001825,.0044,.06)
    T=T@cone(.0044,rs[0],.010,5)
    for a in rs:T=T@cyl(a,dl)
    ab,ao,ach=(p[k]/2 for k in ("bleed_d","out_d","ch_d"))
    hole=cyl(ao,p["out_L"]+.6*ao)@series(p["R_out"]*p["n_out"])
    zh,uh=at_end(hole,zr(ao));zout=zh/p["n_out"]
    zch,uch=at_end(cyl(ach,p["ch_L"]),zout)
    rjet=pr.RHO*p["U0"]/(np.pi*ab*ab)**2
    zb,ub=at_end(cyl(ab,p["bleed_L"]+.6*ab)@series(rjet),zch)
    zd,ud=at_end(T,zb)
    return zd,ud*zb*ub*zch*uch*zout*uh*p["n_out"]

def dc(q,rough):
    main=sum(pr.pipe_drop(q,2*a,dl,rough=rough) for a in rs)
    bleed=pr.pipe_drop(q,db,lb,k=1,rough=rough)
    holes=pr.pipe_drop(q/P["n_out"],P["out_d"],P["out_L"],k=1,rough=rough)
    foam=P["R_out"]*q
    return dict(main_Pa=main,bleed_Pa=bleed,holes_Pa=holes,foam_Pa=foam,total_Pa=main+bleed+holes+foam,
                bleed_Re=pr.re_number(q,db))

res=dict(status="straight-tube screening only; folded CAD and full 3D are pending",
         design=x.tolist(),cases={},flow=[])
# Reproduce exact existing vectorised impedance first.
z_old,_=c02(f)
np.testing.assert_allclose(z_old,O.zin(x,w,A.mouthpiece(w)),rtol=5e-10,atol=1e-6)
res["legacy_impedance_reproduction"]="PASS"
for name,loss,rad in [("legacy","legacy","legacy"),("bessel_unflanged","bessel","unflanged"),("bessel_flanged","bessel","flanged")]:
    zt,ut,*_=pr.network(f,loss,rad)
    zd,ud=c02(f,loss,rad)
    res["cases"][name]=pr.peak_report(f,zt,ut,zd,ud)
    print(name,[(round(r["device"]["cents"],1),round(r["relative_peak_z"],2)) for r in res["cases"][name]])
for q in [.1,.2,.3,.4,.5]:
    smooth=dc(q*.001,0.)
    res["flow"].append(dict(q_L_s=q,smooth=smooth,rough30um=dc(q*.001,30e-6),rough100um=dc(q*.001,100e-6)))
# First nonplane propagating mode in straight circular rigid duct: J'_1 root.
root=float(jnp_zeros(1,1)[0]); rmax=max(x[:6])*1e-3
res["ideal_straight_circular_cutoff_Hz"]={"max_bore":pr.C*root/(2*np.pi*rmax),
                                         "muffler_chamber":pr.C*root/(2*np.pi*(P["ch_d"]/2)),
                                         "note":"Not a bound for bends, taper, discontinuities, coupled cavity eigenmodes or evanescent fields."}
(Path(__file__).parent/"c02_screen_results.json").write_text(json.dumps(res,indent=2)+"\n")
print("0.2L/s",res["flow"][1])
print("ideal cutoff",res["ideal_straight_circular_cutoff_Hz"])
