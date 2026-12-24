"""Item 5c: stack availability, hydrogen and battery gain for every stack rating and battery size, 2025 and 2024.
Stack off = electrolyzer power below the 19.5 % minimum-load limit of its rating (the hours when it makes no hydrogen).
Hydrogen from the PEM model (80 C, 1.5 A/cm2), hours at or above 19.5 % of rating counted; PV-only limited to each rating afterwards.
Usage: python item5c_availability_table.py <step8 hourly> <step9 hourly> <step12 hourly (2024 PVonly, B100)> <step13 hourly (2024 B060, B080)> <step13_pem folder> <out csv>
"""
import sys, itertools, numpy as np, pandas as pd
h8, h9, h12, h13, pemdir, out = sys.argv[1:7]
sys.path.insert(0, pemdir); import pem_model as pem

def h2(P, R, thr=0.195):
    Pc = np.minimum(P, R); u = np.where(Pc >= thr*R, Pc, 0.0)
    kg = np.where(u > 0, pem.kg_from_power(u, R, 1.5, 353.15), 0.0)
    on = u > 0; starts = int(((~np.r_[False, on[:-1]]) & on).sum())
    return kg.sum(), starts

def row(year, label, R, Ah, bat, pv):
    P = bat.PElec_kW.values; off = P < 0.195*R; fl = bat.SOC_pct.values < 20.5
    runs = [len(list(g)) for k, g in itertools.groupby(off) if k]
    kb, sb = h2(P, R); kp, sp = h2(pv.PElec_kW.values, R)
    return dict(year=year, case=label, rating_kW=R, battery_Ah=Ah, hours=len(bat),
                PVonly_kg=round(kp, 1), battery_kg=round(kb, 1), gain_pct=round(100*(kb/kp-1), 1),
                starts_PVonly=sp, starts_battery=sb,
                stack_off_h=int(off.sum()), stack_off_pct=round(100*off.mean(), 1), stack_available_pct=round(100*(1-off.mean()), 1),
                SOC_below_20p5_h=int(fl.sum()), n_outages=len(runs), longest_outage_h=max(runs, default=0),
                median_outage_h=float(np.median(runs)) if runs else 0.0)

rows = []
pv25 = pd.read_csv(f"{h8}/PVonly.csv")
for R, f in [(60, "B060"), (80, "B080"), (100, "B100"), (140, "B140")]:
    rows.append(row(2025, f"{R} kW, 7000 Ah", R, 7000, pd.read_csv(f"{h8}/{f}.csv"), pv25))
for Ah in [1750, 3500, 5250]:
    rows.append(row(2025, f"100 kW, {Ah} Ah", 100, Ah, pd.read_csv(f"{h9}/B100_{Ah}Ah.csv"), pv25))
pv24 = pd.read_csv(f"{h12}/PVonly.csv")
rows.append(row(2024, "60 kW, 7000 Ah", 60, 7000, pd.read_csv(f"{h13}/B060.csv"), pv24))
rows.append(row(2024, "80 kW, 7000 Ah", 80, 7000, pd.read_csv(f"{h13}/B080.csv"), pv24))
rows.append(row(2024, "100 kW, 7000 Ah", 100, 7000, pd.read_csv(f"{h12}/B100.csv"), pv24))
T = pd.DataFrame(rows); T.to_csv(out, index=False)
pd.set_option("display.width", 250)
print(T.drop(columns=["hours"]).to_string(index=False))
