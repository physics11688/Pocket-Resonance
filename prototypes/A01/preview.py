"""True z-buffer orthographic rendering of the exported STL meshes."""
import numpy as np, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt,font_manager
from validate_mesh import load
font_manager.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams['font.family']='Noto Sans CJK JP'
baseH=26+12000/(math.pi*25.5**2);g=.4
pal={'base':(.17,.36,.46),'inlet':(.30,.65,.60),'body':(.24,.47,.58),'outlet':(.30,.65,.60),'gasket_plenum':(.87,.62,.25),'gasket_3':(.87,.62,.25)}
def render(ex,sz=900):
    z1=baseH+g+ex;z2=z1+3+g+ex;z3=z2+55+g+ex
    vp=np.array([.50,-.78,.47]);vp/=np.linalg.norm(vp)
    right=np.cross([0,0,1],vp);right/=np.linalg.norm(right)
    up=np.cross(vp,right);up/=np.linalg.norm(up)
    light=np.array([.2,-.65,.75]);light/=np.linalg.norm(light)
    arr=[];colors=[]
    for name,z,flip in [('base',0,False),('gasket_plenum',z1-g,False),('inlet',z1,False),('gasket_3',z2-g,False),('body',z2,False),('gasket_3',z3-g,False),('outlet',z3+3,True)]:
        t=load(Path('stl')/(name+'.stl'))
        if flip:t[:,:,1:]*=-1
        t[:,:,2]+=z
        n=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);n/=np.linalg.norm(n,axis=1)[:,None]
        vis=n@vp>1e-8
        n=n[vis];t=t[vis]
        bright=.59+.41*np.maximum(n@light,0)
        col=np.clip(np.array(pal[name])[None,:]*bright[:,None]+.09,0,1)
        arr.append(t);colors.append(col)
    mesh=np.concatenate(arr);cl=np.concatenate(colors)
    p=np.stack((mesh@right,-mesh@up,mesh@vp),axis=2)
    mn=p[:,:,:2].reshape(-1,2).min(axis=0);mx=p[:,:,:2].reshape(-1,2).max(axis=0)
    scale=sz*.89/max(mx-mn)
    p[:,:,:2]=(p[:,:,:2]-(mn+mx)/2)*scale+sz/2
    depth=np.full((sz,sz),-np.inf,dtype=np.float32)
    img=np.full((sz,sz,3),[246,249,251],dtype=np.uint8)
    for tri,col in zip(p,cl):
        x0,y0,z0=tri[0];x1,y1,z1=tri[1];x2,y2,z2=tri[2]
        xmin=max(0,int(np.floor(min(x0,x1,x2))));xmax=min(sz-1,int(np.ceil(max(x0,x1,x2))))
        ymin=max(0,int(np.floor(min(y0,y1,y2))));ymax=min(sz-1,int(np.ceil(max(y0,y1,y2))))
        if xmin>xmax or ymin>ymax:continue
        det=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(det)<1e-10:continue
        yy,xx=np.ogrid[ymin:ymax+1,xmin:xmax+1];xx=xx+.5;yy=yy+.5
        u=((y1-y2)*(xx-x2)+(x2-x1)*(yy-y2))/det
        v=((y2-y0)*(xx-x2)+(x0-x2)*(yy-y2))/det
        w=1-u-v
        z=u*z0+v*z1+w*z2
        ds=depth[ymin:ymax+1,xmin:xmax+1]
        m=(u>=-1e-5)&(v>=-1e-5)&(w>=-1e-5)&(z>ds)
        ds[m]=z[m]
        img[ymin:ymax+1,xmin:xmax+1][m]=np.rint(col*255).astype(np.uint8)
    return img
fig=plt.figure(figsize=(12,8),facecolor='#f6f9fb')
for idx,ex in enumerate([0,40]):
    ax=fig.add_axes([.01+.50*idx,.12,.48,.78]);ax.imshow(render(ex));ax.axis('off')
fig.text(.055,.96,'RESONANCE TRAINER  /  A01',fontsize=12,color='#567184',fontweight='bold')
fig.text(.055,.905,'三連共鳴室・マウスピース練習器',fontsize=23,fontweight='bold',color='#183442')
fig.text(.25,.103,'組立状態',ha='center',fontsize=14,fontweight='bold',color='#183442')
fig.text(.75,.103,'分解図（排気プレートを反転して組み立て）',ha='center',fontsize=12,fontweight='bold',color='#183442')
fig.text(.25,.065,'外形 約 φ66 × 94 mm',ha='center',fontsize=11,color='#526778')
fig.text(.75,.065,'実際のSTL形状を描画  /  ボルト・MPは省略',ha='center',fontsize=10,color='#526778')
fig.savefig('ResonanceTrainer-A01-preview.png',dpi=150)
