"""Mode truncation screening for C02-F1 at h=2 mm. Grid convergence separate."""
from pathlib import Path
import json
import numpy as np
import c02_3d_ports as C
def main():
    g,info=C.geometry(2.,3,True)
    assert g is not None
    a=C.reduce(g,32);b=C.reduce(g,48)
    za,ua=C.curve(a);zb,ub=C.curve(b)
    w=2*np.pi*C.F;T,z,_=C.A.trumpet(w);zt,ut=C.A.zin_and_uout(T,z)
    pa,pb=[C.peak_data(C.F,z,u,zt,ut) for z,u in [(za,ua),(zb,ub)]]
    out=dict(grid=info,mode_counts=[32,48],
       relative_complex_input_L2=float(np.linalg.norm(za-zb)/np.linalg.norm(zb)),
       relative_complex_outlet_L2=float(np.linalg.norm(ua-ub)/np.linalg.norm(ub)),
       max_peak_change_Hz=float(max(abs(a['f_Hz']-b['f_Hz']) for a,b in zip(pa,pb))),
       peaks32=pa,peaks48=pb)
    (Path(__file__).parent/'c02_modal_check.json').write_text(json.dumps(out,indent=2)+'\n')
    print(out['relative_complex_input_L2'],out['relative_complex_outlet_L2'],out['max_peak_change_Hz'])
if __name__=='__main__':main()
