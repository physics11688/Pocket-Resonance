"""Check STL files: nondegenerate, edge manifold/orientation and component counts."""
from pathlib import Path
import numpy as np
from collections import Counter,defaultdict
import struct,json
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def load(p):
    b=p.read_bytes()
    n=struct.unpack_from('<I',b,80)[0]
    assert len(b)==84+50*n
    m=np.frombuffer(b[84:],dtype=np.dtype([('normal','<f4',(3,)),('verts','<f4',(3,3)),('attr','<u2')]))
    return np.array(m['verts'],dtype=np.float64)
def inspect(p):
    t=load(p)
    # merge vertex coordinates within CAD export precision
    vv,ix=np.unique(np.round(t.reshape(-1,3),5),axis=0,return_inverse=True)
    f=ix.reshape(-1,3)
    e=np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]))
    es=np.sort(e,axis=1)
    _,inv,count=np.unique(es,axis=0,return_counts=True,return_inverse=True)
    balance=np.bincount(inv,weights=np.where(e[:,0]<e[:,1],1.,-1.))
    deg=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)<1e-10
    G=coo_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(len(vv),len(vv))).tocsr()
    ncomp,_=connected_components(G,directed=False)
    volume=np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6
    bounds=t.reshape(-1,3)
    return dict(file=p.name,triangles=len(t),components=int(ncomp),edge_nonmanifold=int(np.sum(count!=2)),
                inconsistent_edges=int(np.sum(balance!=0)),degenerate_triangles=int(deg.sum()),volume_cm3=volume/1000,
                size_mm=(bounds.max(axis=0)-bounds.min(axis=0)).tolist())
if __name__=='__main__':
    rows=[inspect(p) for p in sorted(Path("stl").glob("*.stl"))]
    for r in rows:
        print(r)
        expected=3 if r['file']=='fit_gauge.stl' else 1
        assert r['components']==expected and r['edge_nonmanifold']==r['inconsistent_edges']==r['degenerate_triangles']==0 and r['volume_cm3']>0
    Path('mesh_validation.json').write_text(json.dumps(rows,indent=2))
