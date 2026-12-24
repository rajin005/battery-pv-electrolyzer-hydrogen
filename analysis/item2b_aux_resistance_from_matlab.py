"""Item 2b/5a: read the MATLAB step-10 hourly files (R003, R00075, AUX2, AUX5; 100 kW) and compare with the original B100 and PVonly.
Usage: python item2b_aux_resistance_from_matlab.py <step8 hourly folder> <step10 hourly folder> <step13_pem folder> <out folder>
Aux cases: model PElec = stack + a*R while on, so stack = PElec - a*R; hydrogen counted when stack >= 19.5% of rating.
PV-only with the same aux: stack = min(PElec - a*R, R), on when >= 19.5% R (aux only drawn while on)."""
import sys, numpy as np, pandas as pd
h8, h10, pemd, out = sys.argv[1:5]; sys.path.insert(0, pemd); import pem_model as pem
R, THR = 100.0, 0.195
def kg(stack):
    on = stack >= THR*R; return float(np.where(on, pem.kg_from_power(np.minimum(stack, R), R, 1.5, 353.15), 0).sum()), int(on.sum())
pv = pd.read_csv(f"{h8}/PVonly.csv").PElec_kW.values; rows = []
for name, a in [("B100 (original, Rs 0.018)", 0.0), ("R003", 0.0), ("R00075", 0.0), ("AUX2", 0.02), ("AUX5", 0.05)]:
    p = f"{h8}/B100.csv" if name.startswith("B100") else f"{h10}/{name}.csv"
    b = pd.read_csv(p); st = b.PElec_kW.values - a*R
    kb, hb = kg(st); kp, hp = kg(np.minimum(pv - a*R, R))
    rows.append(dict(case=name, aux_frac=a, H2_battery_kg=kb, hours_on_battery=hb, H2_PVonly_same_aux_kg=kp, gain_pct=100*(kb-kp)/kp,
                     SOC_end_pct=b.SOC_pct.iloc[-1], SOC_min_pct=b.SOC_pct.min()))
T = pd.DataFrame(rows); T.to_csv(f"{out}/item2b_matlab_aux_resistance.csv", index=False); print(T.round(2).to_string(index=False))
