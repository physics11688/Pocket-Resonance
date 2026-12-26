"""Read a STEP back, mesh it and compare with the STL.  Usage: python3 step_check.py a.step a.stl"""
import sys, numpy as np, manifold3d as m3, trimesh
from OCP.STEPControl import STEPControl_Reader
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRep import BRep_Tool
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_REVERSED
from OCP.TopoDS import TopoDS
from OCP.TopLoc import TopLoc_Location
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp
r = STEPControl_Reader(); r.ReadFile(sys.argv[1]); r.TransferRoots(); s = r.OneShape(); g = GProp_GProps(); BRepGProp.VolumeProperties_s(s, g); n = 0; e = TopExp_Explorer(s, TopAbs_SOLID)
while e.More(): n += 1; e.Next()
print("solids", n, "valid", BRepCheck_Analyzer(s).IsValid(), "volume cc", round(g.Mass() / 1e3, 2)); BRepMesh_IncrementalMesh(s, .02, False, .1, True); V, F, o = [], [], 0; e = TopExp_Explorer(s, TopAbs_FACE); miss = 0
while e.More():
    f = TopoDS.Face_s(e.Current()); l = TopLoc_Location(); t = BRep_Tool.Triangulation_s(f, l)
    if t is None: miss += 1; e.Next(); continue
    V += [[*(lambda p: (p.X(), p.Y(), p.Z()))(t.Node(i + 1).Transformed(l.Transformation()))] for i in range(t.NbNodes())]; q = np.array([t.Triangle(i + 1).Get() for i in range(t.NbTriangles())]) - 1 + o
    F.append(q[:, ::-1] if f.Orientation() == TopAbs_REVERSED else q); o = len(V); e.Next()
A = trimesh.Trimesh(np.array(V), np.concatenate(F)); A.merge_vertices(digits_vertex=5); A.update_faces(A.nondegenerate_faces()); B = trimesh.load(sys.argv[2]); print("faces without mesh", miss, "mesh watertight", A.is_watertight, "volume", round(A.volume / 1e3, 2), "STL", round(B.volume / 1e3, 2))
from scipy.spatial import cKDTree
rng = np.random.default_rng(0)
for a, b, t in ((A, B, "STEP->STL"), (B, A, "STL->STEP")):
    p = trimesh.sample.sample_surface(a, 60000, seed=1)[0]; q, i = trimesh.sample.sample_surface(b, 1500000, seed=2); d, j = cKDTree(q).query(p); h = np.abs(((p - q[j]) * b.face_normals[i[j]]).sum(1)); k = np.argsort(-d)[:4]
    print(t, "distance mm: plane 50/99/99.9/max %", np.round(np.percentile(h, [50, 99, 99.9, 100]), 3), "nearest point max", np.round(d[k], 2), "at", p[k].round(1).tolist())
