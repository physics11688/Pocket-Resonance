"""R43B main air volume. 3-D P1 tetrahedral Helmholtz, consistent mass.
Rigid inlet/walls, pressure release at outlet. Coordinates in mm.
"""
from pathlib import Path
import json
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh
root=Path(__file__).parent
p=json.loads((root/'r43b.json').read_text())['main']
length=1000*p[-1]
def mesh(k,n,R,pitch=30):
    xy=[[0.,0.]]
    for j in range(1,k+1):
        a=np.arange(6*j)*np.pi/(3*j)
        xy.extend(j/k*np.c_[np.cos(a),np.sin(a)])
    xy=np.array(xy)
    m=len(xy)
    a,b,c=np.sort(Delaunay(xy).simplices,axis=1).T
    cells=np.vstack([np.c_[a,b,c,c+m],np.c_[a,b,b+m,c+m],np.c_[a,a+m,b+m,c+m]])
    cells=(cells[None,:,:]+m*np.arange(n)[:,None,None]).reshape(-1,4)
    s=np.linspace(0,length,n+1)
    r=np.interp(s,np.linspace(0,length,16),p[:-1])
    if R:
        h=pitch/(2*np.pi)
        q=np.hypot(R,h)
        u=s/q
        center=np.c_[R*np.cos(u),R*np.sin(u),h*u]
        e=np.c_[-np.cos(u),-np.sin(u),0*u]
        f=np.c_[h*np.sin(u),-h*np.cos(u),0*u+R]/q
    else:
        center=np.c_[s*0,s*0,s]
        e=np.tile([1.,0,0],(len(s),1))
        f=np.tile([0.,1,0],(len(s),1))
    pts=center[:,None,:]+r[:,None,None]*(e[:,None,:]*xy[None,:,0,None]+f[:,None,:]*xy[None,:,1,None])
    return pts.reshape(-1,3),cells,m
def solve(k,n,R):
    pts,t,m=mesh(k,n,R)
    J=pts[t[:,1:]]-pts[t[:,:1]]
    vol=abs(np.linalg.det(J))/6
    assert vol.min()>1e-7
    G=np.linalg.inv(J)@np.vstack([-np.ones(3),np.eye(3)]).T
    def matrix(values):
        i=np.repeat(t,4,axis=1).ravel()
        j=np.tile(t,(1,4)).ravel()
        return coo_matrix((values.ravel(),(i,j)),shape=(len(pts),)*2).tocsr()[:-m,:-m]
    K=matrix(vol[:,None,None]*(G.transpose(0,2,1)@G))
    M=matrix(vol[:,None,None]*(np.eye(4)+1)/20)
    ev=eigsh(K,k=9,M=M,sigma=0,return_eigenvectors=False,tol=1e-9,v0=np.ones(K.shape[0]))
    return dict(nodes=len(pts),tet=len(t),volume_cc=vol.sum()/1000,hz=(343000*np.sqrt(np.sort(ev))/(2*np.pi)).tolist())
if __name__=='__main__':
    out=[]
    for k,n in [(2,300),(3,450),(4,600),(5,750),(6,900)]:
        a,b=[solve(k,n,R) for R in [0,70]]
        shifts=1200*np.log2(np.array(b['hz'])/a['hz'])
        print(k,n,b['tet'],np.round(shifts,2),flush=True)
        out.append(dict(k=k,n=n,straight=a,helix=b,cent=shifts.tolist()))
    (root/'r44.json').write_text(json.dumps(out,indent=2))
