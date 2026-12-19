"""Non-CAD exploration of a lower mean-pressure-loss closed-pipe exhaust.

Only the exhaust diameter/length varies. No claim of product performance.
Use identical 1D topology, boundary model, foam and target frequencies as review.
"""
from pathlib import Path
import json
import numpy as np
from scipy.signal import find_peaks
from physics_review import network, peak_report, dc_v01, P, TARGET

f=np.arange(100.,1050.01,.25)
baseline=network(f,"bessel","unflanged",P)
reference=baseline[:2]
# Same nominal acoustic mass L/S suggests scaling L with d^2; it is only
# a screening heuristic because the actual tube is distributed, not lumped.
rows=[]
for diam in [3,3.5,4,4.5,5]:
    for ratio in ([1.] if diam==3 else [.60,.80,1.0,1.20]):
        p=dict(P,bleed_d=diam*.001,bleed_L=.1*(diam/3)**2*ratio)
        a=network(f,"bessel","unflanged",p,reference=reference)
        metrics=peak_report(f,*a)
        peak_data=[r["device"] for r in metrics if r["device"]]
        peak_ratios=[r["relative_peak_z"] for r in metrics if r["relative_peak_z"] is not None]
        rows.append(dict(diameter_mm=diam,length_mm=p["bleed_L"]*1000,
             acoustic_mass_relative=ratio,peaks_found=len(peak_data),
             max_abs_cents=max(abs(r["cents"]) for r in peak_data) if peak_data else None,
             min_relative_peak_z=min(peak_ratios) if peak_ratios else None,
             max_relative_peak_z=max(peak_ratios) if peak_ratios else None,
             worst_equal_pressure_dB=max(r["relative_outlet_transfer_same_pressure_dB"] for r in metrics),
             worst_equal_flow_dB=max(r["relative_outlet_transfer_same_acoustic_flow_dB"] for r in metrics),
             estimated_total_Pa_0p2_Lps=dc_v01(.0002,p)["total_pa"],
             estimated_total_Pa_0p4_Lps=dc_v01(.0004,p)["total_pa"],
             rows=metrics))
# Screening gates are engineering assumptions, not established clinical or
# musical requirements. Baseline itself is near the ±25-cent gate.
def passes(r):
    return (r["peaks_found"]==len(TARGET) and r["max_abs_cents"]<=25 and
            .45<=r["min_relative_peak_z"] and r["max_relative_peak_z"]<=1.4 and
            r["worst_equal_pressure_dB"]<=-20)
feasible=[r for r in rows if passes(r)]
feasible.sort(key=lambda r:r["estimated_total_Pa_0p2_Lps"])
for r in rows:
    print(f'{r["diameter_mm"]:4.1f}mm x {r["length_mm"]:6.1f}mm | {r["max_abs_cents"]:5.1f}c | minZ {r["min_relative_peak_z"]:.2f} | worst {r["worst_equal_pressure_dB"]:5.1f}dB | {r["estimated_total_Pa_0p2_Lps"]:6.0f}Pa | {"PASS" if passes(r) else "-"}')
out=dict(status="1D screening only; no CAD or measurements",gates=dict(max_abs_cents=25,min_Z_ratio=.45,max_Z_ratio=1.4,worst_equal_pressure_dB=-20),cases=rows,feasible_sorted=feasible)
if feasible:
    best=feasible[0]
    print("lowest DC drop among screened-feasible cases:",{k:v for k,v in best.items() if k!="rows"})

    # One-at-a-time stress tests: assumed dimensional/foam/flow variation,
    # not a tolerance guarantee. Include all significant extra local peaks.
    pb=dict(P,bleed_d=best["diameter_mm"]*.001,bleed_L=best["length_mm"]*.001)
    stress=[]
    perturbations=[("nominal",{}),("diameter_minus_0p15mm",{"bleed_d":pb["bleed_d"]-.00015}),
                   ("diameter_plus_0p15mm",{"bleed_d":pb["bleed_d"]+.00015}),
                   ("length_minus_5pct",{"bleed_L":.95*pb["bleed_L"]}),
                   ("length_plus_5pct",{"bleed_L":1.05*pb["bleed_L"]}),
                   ("flow_0p1",{"U0":1e-4}),("flow_0p4",{"U0":4e-4}),
                   ("half_foam_R",{"R_out":1e6}),("double_foam_R",{"R_out":4e6}),
                   ("no_foam",{"R_out":0})]
    for name,change in perturbations:
        p=dict(pb,**change)
        a=network(f,"bessel","unflanged",p,reference=reference)
        rr=peak_report(f,*a)
        peaks,_=find_peaks(abs(a[2]),prominence=5e6)
        in_band=peaks[(f[peaks]>=TARGET[0]-58.25)&(f[peaks]<TARGET[-1]+58.25)]
        m=[r["device"] for r in rr if r["device"]]
        min_z=min((r["relative_peak_z"] for r in rr if r["relative_peak_z"] is not None),default=0)
        stress.append(dict(case=name,peaks_found=len(m),max_abs_cents=max(abs(r["cents"]) for r in m),
                           min_Z_ratio=min_z,worst_equal_pressure_dB=max(r["relative_outlet_transfer_same_pressure_dB"] for r in rr),
                           significant_peaks_Hz=f[in_band].tolist(),
                           estimated_drop_at_case_flow_Pa=dc_v01(p["U0"],p)["total_pa"]))
        print("stress",stress[-1])
    out["stress_best"]=stress
(Path(__file__).parent/"bleed_sweep_results.json").write_text(json.dumps(out,indent=2)+"\n")
