"""C02-F1: repair only the near-closed bleed-to-muffler connection.

Regenerate the original C02 first with cad/cad_v02.py. This script uses the
same geometric endpoint expression, unions a full Ø4.91 mm vertical hole
from one bleed radius below its original end to 2 mm above the chamber floor,
and subtracts the same hole from the body. Original files are not changed.
The lid is unchanged. Requires trimesh, manifold3d. Not a validated product.
"""
from pathlib import Path
import sys,json,shutil,hashlib
import numpy as np
import trimesh
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'sim/review'))
import c02_geometry as G

def watertight(mesh):
    return bool(mesh.is_watertight and mesh.is_winding_consistent and mesh.volume>0)

def floor_area(mesh,step=.025):
    x=np.arange(-21+step*.31,21,step);y=np.arange(-21+step*.57,21,step)
    # chamber above floor already supplies full disk, so evaluate just below
    # the floor to determine the actual entrance, also verify the swept CAD.
    p=G.ray_inside(mesh.triangles,x,y,np.array([G.ZF-.02]))[:,:,0]
    p&=(x[:,None]**2+y[None,:]**2)<21**2
    return float(p.sum()*step**2)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def main():
    src=HERE/'stl_v02';out=HERE/'stl_v02_portfix';out.mkdir(exist_ok=True)
    body=trimesh.load_mesh(src/'body.stl');air=trimesh.load_mesh(src/'air_domain.stl')
    assert watertight(body) and watertight(air)
    lo,hi=G.EXT_FIXED
    tool=trimesh.creation.cylinder(radius=G.BR,height=hi[2]-lo[2],sections=24)
    tool.apply_translation((lo+hi)/2)
    newbody=trimesh.boolean.difference([body,tool],engine='manifold')
    newair=trimesh.boolean.union([air,tool],engine='manifold')
    print('checking closed connected meshes',flush=True)
    for m in [newbody,newair]:
        assert watertight(m)
        assert len(m.split(only_watertight=False))==1
    assert np.allclose(newbody.bounds,body.bounds,atol=.01)
    a0=floor_area(air);a1=floor_area(newair)
    assert a0<.1*np.pi*G.BR**2 and a1>.95*np.pi*G.BR**2
    for m,p in [(newbody,out/'body.stl'),(newair,out/'air_domain.stl')]:m.export(p)
    shutil.copy2(src/'lid.stl',out/'lid.stl')
    shutil.copy2(src/'centerline.csv',out/'centerline.csv')
    res=dict(status='CAD repair only; not printed or tested',source_cad='C02 c099109',
             location_mm=G.BEND.tolist(),tool_start_mm=lo.tolist(),tool_end_mm=hi.tolist(),diameter_mm=float(2*G.BR),
             actual_original_floor_area_mm2=a0,actual_repaired_floor_area_mm2=a1,
             nominal_bleed_area_mm2=float(np.pi*G.BR**2),air_volume_cc_before=float(air.volume/1000),
             air_volume_cc_after=float(newair.volume/1000),body_volume_cc_before=float(body.volume/1000),
             body_volume_cc_after=float(newbody.volume/1000),body_connected_watertight=True,air_connected_watertight=True)
    res['sha256']={p.name:sha(p) for p in [out/'body.stl',out/'air_domain.stl',out/'lid.stl']}
    (out/'design_portfix.json').write_text(json.dumps(res,indent=2)+'\n')
    print(json.dumps(res,indent=2),flush=True)

if __name__=='__main__':main()
