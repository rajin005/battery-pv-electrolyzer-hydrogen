"""Auxiliary-load cases and the stack rating by battery capacity grid (2025).
Usage: python make_extra_tables.py <data/hourly_2025> <electrolyzer folder> <output folder>"""
import sys, itertools, numpy as np, pandas as pd
hd, pemdir, out = sys.argv[1:4]; sys.path.insert(0, pemdir); import pem_model as pem

def run(P, R, a=0.0):
    st = np.minimum(P - a*R, R); on = st >= 0.195*R
    kg = np.where(on, pem.kg_from_power(np.where(on, st, 0), R), 0.0).sum()
    return kg, int((on & ~np.r_[False, on[:-1]]).sum()), on

pv = pd.read_csv(f"{hd}/PVonly.csv").PElec_kW.values

def row(case, R, Ah, a, name):
    b = pd.read_csv(f"{hd}/{name}.csv"); kb, sb, on = run(b.PElec_kW.values, R, a); kp, sp, _ = run(pv, R, a)
    L = [len(list(g)) for k, g in itertools.groupby(~on) if k]
    return dict(case=case, rating_kW=R, battery_Ah=Ah, aux_frac=a, PVonly_kg=round(kp, 1), battery_kg=round(kb, 1), gain_pct=round(100*(kb/kp-1), 1),
                starts_PVonly=sp, starts_battery=sb, hours_on_battery=int(on.sum()), stack_off_h=int((~on).sum()), stack_off_pct=round(100*(~on).mean(), 1),
                n_outages=len(L), longest_outage_h=max(L, default=0), SOC_end_pct=round(b.SOC_pct.iloc[-1], 1), SOC_min_pct=round(b.SOC_pct.min(), 1))

c = [(f"{r} kW, 7000 Ah", r, 7000, 0, f"B{r:03d}") for r in (60, 80, 100, 140)]
for r in (60, 80, 140):
    c += [(f"{r} kW, {int(a*100)} % aux", r, 7000, a, f"P{r:03d}_{t}") for a, t in ((0.02, "AUX2"), (0.05, "AUX5"))]
c += [("100 kW, 2 % aux", 100, 7000, .02, "AUX2"), ("100 kW, 5 % aux", 100, 7000, .05, "AUX5")]
pd.DataFrame([row(*x) for x in c]).sort_values(["rating_kW", "aux_frac"]).to_csv(f"{out}/extra_runs_table.csv", index=False)

g = [(60, 3500, "G060_3500"), (60, 7000, "B060"), (60, 10500, "G060_10500"), (100, 3500, "B100_3500Ah"), (100, 7000, "B100"),
     (100, 10500, "B10500"), (140, 3500, "G140_3500"), (140, 7000, "B140"), (140, 10500, "G140_10500")]
gr = pd.DataFrame([row(f"{r}/{a}", r, a, 0, f) for r, a, f in g]).sort_values(["rating_kW", "battery_Ah"])
gr.to_csv(f"{out}/grid_3x3.csv", index=False); print(gr[["case", "battery_kg", "gain_pct", "stack_off_h", "starts_battery"]].to_string(index=False))
