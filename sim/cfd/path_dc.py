"""Whole-air-column static pressure loss by 3D laminar CFD (bend_cfd.py), mouthpiece excluded, for the
SAME treatment of trumpet and device.  Trumpet: acoustics.trumpet bore, 2 U-bends of centre radius 28 mm
(tuning slide, bell bow), straight valves (no valve-passage losses: favours the trumpet).
Device: main bore only as a planar serpentine of N equal runs with U-bends of centre radius RB, or a coil.
Reports dp in Pa of total pressure inlet->outlet (outlet kinetic energy counted as lost only for the trumpet).
Usage: python3 path_dc.py <q L/s> trumpet|trumpet0 | <design.json> <N:RB | coil:Rc | straight>"""
import sys, os, json
import numpy as np
import bend_cfd as B
RHO, ETA = 1.18, 1.85e-5
def poly(segs):   # segs in units of inlet d
    st=[(np.zeros(3),np.array([1.,0,0]),np.array([0,1.,0]))]; return ','.join(segs)
def main(q,kind,lay=None,tag='x',**kw):
    q=q*1e-3
    if kind.startswith('trumpet'):
        x=np.linspace(0,1.33,400); eps=.75; x0=.47/((.061/.00585)**(1/eps)-1); r=np.where(x<.24,.0046+(.00585-.0046)*x/.24,np.where(x<.86,.00585,0)); m=x>=.86; r[m]=.061*((x0)/(np.maximum(1.33-x[m],0)+x0))**eps
        r=np.minimum(r,.012); keep=x<=1.27; x,r=x[keep],r[keep]; L=x[-1]; d0=2*r[0]
        b=np.pi*.028
        spec=f"s{.40/d0},b180:{.028/d0},s{.34/d0},b180:{.028/d0},s{(L-.74-2*b)/d0}" if kind=='trumpet' else f"s{L/d0}"
    else:
        p=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','results',kind)))['tv']; a=np.array([p[k] for k in sorted((k for k in p if k[0]=='a' and k[1:].isdigit()),key=lambda k:int(k[1:]))])*1e-3
        L=p['L_mm']*1e-3; x=np.linspace(0,L,len(a)); r=a; d0=2*r[0]
        if lay=='straight': spec=f"s{L/d0}"
        elif lay.startswith('coil'): Rc=float(lay[5:])*1e-3; spec=f"b{np.degrees(L/Rc)}:{Rc/d0}"
        else:
            n,RB=lay.split(':'); n=int(n); RB=float(RB)*1e-3; h=(L-(n-1)*np.pi*RB)/n; spec=','.join(f"s{h/d0}"+(f",b180:{(-1)**i*RB/d0}" if i<n-1 else '') for i in range(n))
    U=q/(np.pi*r[0]**2); Re=RHO*U*d0/ETA; rad=lambda s: np.interp(s*L,x,r)/r[0]
    if 'coil' in str(lay):   # small pitch so the torus does not overlap itself
        st,seg,LL=B.path(spec,dsb=10.); n=len(st); st=[(c+np.array([0,0,1.])*2.2*i/36,t,nn) for i,(c,t,nn) in enumerate(st)]; spec=(st,seg,LL)
    o=B.run(f'/tmp/claude-0/s/576016542813/scratchpad/cfd/{tag}',Re,spec,rad=rad,**kw)
    sc=RHO*U*U; dyn_in=sc/2*4/3*1.5   # parabolic kinetic-energy flux factor 2
    ke=lambda rr:RHO*(q/np.pi/rr**2)**2/2*2
    dp=o['dp']*sc+ke(r[0])-ke(r[-1]); out=dict(kind=kind,lay=lay,q=q,Re=Re,dp_static=o['dp']*sc,dp_total=dp,ke_out=ke(r[-1]),osc=o['dp_osc']*sc,sec=o['sec']); print('RES',json.dumps(out),flush=True)
if __name__=='__main__': main(float(sys.argv[1]),sys.argv[2],sys.argv[3],sys.argv[4],**{k:int(v) for k,v in (a.split('=') for a in sys.argv[5:])})
