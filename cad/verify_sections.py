import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, trimesh, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
b=trimesh.load(os.path.join(ROOT, "cad/stl/body.stl"))
print("bounds",b.bounds.round(1), "watertight",b.is_watertight, "bodies",len(b.split(only_watertight=False)))
# slices: vertical section through axis at several angles + horizontal
fig,axs=plt.subplots(1,3,figsize=(15,7))
for ax,(o,n,title) in zip(axs,[((0,0,0),(0,1,0),"XZ section (y=0)"),((0,0,0),(1,0,0),"YZ section (x=0)"),((0,0,0),(np.cos(2.0),np.sin(2.0),0),"section at 115deg")]):
    s=b.section(plane_origin=o,plane_normal=n)
    p,_=s.to_2D()
    for e in p.discrete: ax.plot(*e.T,'k',lw=.6)
    ax.set_aspect('equal'); ax.set_title(title)
plt.tight_layout(); plt.savefig(os.path.join(ROOT, "figures/verify_sections.png"),dpi=110)
