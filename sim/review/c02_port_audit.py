"""Reproducible figure and aperture sweep on the regenerated *actual* STL.
Run cad/cad_v02.py and cad/cad_v02_portfix.py first. No files overwritten.
"""
from pathlib import Path
import json
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import c02_geometry as G
HERE=Path(__file__).parent
def samples(mesh,z,step=.025):
    x=G.BEND[0]+np.arange(-5+step*.31,5,step)
    y=G.BEND[1]+np.arange(-5+step*.57,5,step)
    m=G.ray_inside(mesh.triangles,x,y,np.array([z]))[:,:,0]
    return x,y,m,float(m.sum()*step**2)
def main():
    old=trimesh.load_mesh(G.ROOT/'cad/stl_v02/air_domain.stl')
    fix=trimesh.load_mesh(G.ROOT/'cad/stl_v02_portfix/air_domain.stl')
    data={'status':'CAD only; not measured', 'floor_mm':G.ZF,'nominal_mm2':float(np.pi*G.BR**2),'sections':[]}
    for depth in [-2.5,-2,-1,-.5,-.1,-.02,-.001]:
        data['sections'].append(dict(z_relative_mm=depth,old_mm2=samples(old,G.ZF+depth)[3],fixed_mm2=samples(fix,G.ZF+depth)[3]))
    data['grid_check']={str(h):dict(old_mm2=samples(old,G.ZF-.02,h)[3],fixed_mm2=samples(fix,G.ZF-.02,h)[3]) for h in [.1,.05,.025,.0125]}
    fig,axes=plt.subplots(1,2,figsize=(8.6,4.6),layout='constrained')
    for ax,m,title in zip(axes,[old,fix],['Original C02','C02-F1 (repaired)']):
        x,y,img,area=samples(m,G.ZF-.02)
        ax.imshow(img.T,cmap='Blues',origin='lower',extent=(x[0]-G.BEND[0],x[-1]-G.BEND[0],y[0]-G.BEND[1],y[-1]-G.BEND[1]),vmin=0,vmax=1)
        a=np.linspace(0,2*np.pi,100)
        ax.plot(G.BR*np.cos(a),G.BR*np.sin(a),'--',color='#e28a21',label='nominal Ø4.91 mm')
        ax.set(xlabel='Local x [mm]',ylabel='Local y [mm]',title=f'{title}\nOpen area: {area:.2f} mm²',aspect='equal')
        ax.set_xlim(-4,4);ax.set_ylim(-4,4);ax.legend(loc='upper left',fontsize=8)
    fig.suptitle('Actual STL cut 0.02 mm below muffler floor (CAD analysis)')
    fig.savefig(HERE/'c02_port_audit.png',dpi=150)
    (HERE/'c02_port_audit.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))
if __name__=='__main__':main()
