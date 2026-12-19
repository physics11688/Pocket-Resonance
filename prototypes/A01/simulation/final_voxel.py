import json
from pathlib import Path
import numpy as np
import voxel_check as v
f=json.loads(Path('final_design.json').read_text())
v.Lo[:]=f['x'][14:17]
r=[v.solve(1.5),f['final_fine'],v.solve(.85)]
Path('final_voxel.json').write_text(json.dumps(r,indent=2))
