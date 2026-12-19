import numpy as np,json
from pathlib import Path
import voxel_check as v
from scipy.optimize import lsq_linear
target=np.array([230,345,465.])
base=v.Lo.copy()
r0=v.solve(1.5)
f0=np.asarray(r0['frequency_Hz'][:3])
# use fine-vs-coarse offset at nominal geometry to improve coarse estimate
basefine=np.array([225.42165632551087,339.9038286598242,445.4473935469177])
J=np.zeros((3,3))
for j in range(3):
    v.Lo[:]=base; v.Lo[j]-=2.0
    J[:,j]=(np.array(v.solve(1.5)['frequency_Hz'][:3])-f0)/(-2)
print('J',J,flush=True)
s=lsq_linear(J,target-basefine,bounds=(-8,6))
new=np.round(base+s.x,1)
v.Lo[:]=new
print('proposed Lo',new,'predicted fine',basefine+J@(new-base),flush=True)
rf=v.solve(1.0)
ff=np.array(rf['frequency_Hz'][:3])
# correction using same approximate sensitivity; avoid excessive change
s2=lsq_linear(J,target-ff,bounds=(-3,3))
v.Lo[:]=np.round(new+s2.x,1)
print('corrected Lo',v.Lo,flush=True)
r2=v.solve(1.0)
newx=v.x.copy()
newx[14:17]=v.Lo
p=Path('final_design.json')
p.write_text(json.dumps(dict(x=newx.tolist(),initial_coarse=r0,first_tuned=rf,final_fine=r2,training_targets_Hz=target.tolist(),sensitivity_Hz_per_mm=J.tolist()),indent=2))
print(p.read_text())
