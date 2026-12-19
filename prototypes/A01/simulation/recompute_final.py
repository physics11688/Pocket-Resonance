import json,sys
from pathlib import Path
import numpy as np
import voxel_check as v
data=json.loads(Path('final_design.json').read_text())
v.Lo[:]=data['x'][14:17]
results=[v.solve(float(a)) for a in sys.argv[1:] or ['1.5','1.0']]
Path('recomputed_voxel.json').write_text(json.dumps(results,indent=2))
