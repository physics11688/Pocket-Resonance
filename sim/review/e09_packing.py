"""Envelope bookkeeping before CAD. Not a collision-checked geometry or STL."""
from pathlib import Path
import json,numpy as np
HERE=Path(__file__).parent
d=json.loads((HERE/'e05_broadband_results.json').read_text())
x=d['termination']
R=36.;wall=3.;turn_wall=2.;slope=.06;RB=14.;theta_end=np.pi/2-np.arctan(slope);start=RB*theta_end
dth=.02;nturn=round(2*np.pi/dth)
def ext(r):
    r=r/np.sqrt(1+(1-np.pi/4)/np.pi);return r,r*np.sqrt(2)
def packing(a):
    p=a['main'];length=p[-1]*1000
    def r(s):return np.interp(s,np.linspace(0,length,len(p)-1),p[:-1])
    s=[start];z=[-28-10-RB*np.sin(theta_end)];th=[0.]
    while s[-1]<length:
        i=len(s);zn=z[-1]-slope*R*dth
        if i>=nturn:zn=min(zn,z[i-nturn]-ext(r(s[i-nturn]))[0]-ext(r(s[-1])+.3)[1]-turn_wall)
        s.append(s[-1]+np.hypot(R*dth,zn-z[-1]));z.append(zn);th.append(th[-1]+dth)
    height=-z[-1]+ext(max(p[:-1]))[0]+wall
    outer_r=R+ext(max(p[:-1]))[0]+wall
    core_r=R-ext(max(p[:-1]))[0]-turn_wall
    # Stack four cavities as ideal coaxial cylinders (actual E2 layout
    # cannot use this arrangement until the ducts and access are routed).
    radii=[x[3],x[7],16.,16.];vol=[x[2],x[6],x[10],x[14]]
    ls=[v*1000/(np.pi*r*r) for v,r in zip(vol,radii)]
    stack=sum(ls)+2.*5
    return dict(main_helix_R_mm=R,main_envelope_diameter_mm=2*outer_r,main_envelope_height_mm=height,
                main_turns=th[-1]/(2*np.pi),ideal_clear_core_diameter_mm=2*core_r,
                ideal_four_cavity_axial_stack_mm=stack,ideal_cavity_lengths_mm=ls,internal_air_cc=a['main_cc']+a['termination_cc'],
                maximum_cavity_radius_mm=max(radii),clearance_at_largest_cavity_mm=core_r-max(radii),
                note='Only main swept envelope and ideal cylinder stack; no ducts, baffles, connections, print access, or collision tests.')
results={str(a['weight']):packing(a) for a in d['results']}
(HERE/'e09_packing.json').write_text(json.dumps(dict(status='envelope feasibility bookkeeping only, no CAD or print-ready claim',results=results),indent=2)+'\n')
print(json.dumps(results,indent=2))
