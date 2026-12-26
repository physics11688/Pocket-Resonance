"""Can the one-piece body be printed upright without support? Overhang areas, free spans of the ceilings, solid that starts in mid-air (computed geometry).\nUsage: python3 overhang_check.py [body.stl] [layout.json]"""
import sys,json; sys.path[:0]=['.','../cad']
import numpy as np, trimesh, cad_tv2 as C
m = trimesh.load(sys.argv[1] if len(sys.argv) > 1 else '../cad/tv2_r1e/one_piece.stl'); n=m.face_normals; a=m.area_faces; z=m.triangles_center[:,2]
for lab,c in (('flat (within 10 deg)',np.cos(np.radians(10))),('steeper than 45 deg overhang',.7072)):
    k=(n[:,2]<-c)&(z>.5); h,e=np.histogram(z[k],bins=[0,5,20,60,110,116,135,150,153,160,164],weights=a[k]); print(lab,'mm2 by z',{f'{int(e[i])}-{int(e[i+1])}':round(float(h[i]),1) for i in range(len(h)) if h[i]>1})
p=json.load(open('results/tv2_r1.json'))['tv']; L=json.load(open(sys.argv[2] if len(sys.argv) > 2 else 'results/layout_tv2_r1e.json')); body,air,rep=C.build(p,L)
for zz in (151.8, 162.6):
    s=air.slice(zz)
    for q in s.decompose():
        r=max(r for r in np.arange(0,16,.5) if q.offset(-r,C.m3.JoinType.Round).area()>0); print('air at',zz,'area',round(q.area()),'free span about',2*r)
# does anything start in mid-air? new islands of solid from slice to slice
prev=body.slice(.5); isl=[]
for zz in np.arange(1.,163.9,.5):
    s=body.slice(zz)
    for q in s.decompose():
        if q.area()>.3 and (q^prev).area()<.01: isl.append((round(zz,1),round(q.area(),1),np.round(q.bounds(),0).tolist()))
    prev=s
print('islands starting in mid-air',isl)
