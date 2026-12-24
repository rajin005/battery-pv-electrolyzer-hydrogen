"""Result tables from the step 8 hourly series and the PEM model (80 C, 1.5 A/cm2).
Usage: python make_tables.py <step8 hourly folder> <step13_pem folder> <out folder>"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); import pem_model as pem
hd, out = sys.argv[1], sys.argv[3]
files = {60: "B060", 80: "B080", 100: "B100", 140: "B140"}
pv = pd.read_csv(f"{hd}/PVonly.csv")
rows, dec = [], []
def run(P, R, thr):
    Pc = np.minimum(P, R); u = np.where(Pc >= max(thr*R, 1e-9), Pc, 0.0)
    kg = np.where(u > 0, pem.kg_from_power(u, R, 1.5, 353.15), 0.0)
    on = u > 0; starts = int(((~np.r_[False, on[:-1]]) & on).sum())
    return dict(E=u.sum(), kg=kg.sum(), hours_on=int(on.sum()), starts=starts, load=100*u[on].mean()/R if on.any() else 0,
                above_cap=(P-Pc).clip(0).sum(), below_min=Pc[(Pc > 0) & ~on].sum(), cf=100*u.sum()/(R*len(P)))
for R, key in files.items():
    bat = pd.read_csv(f"{hd}/{key}.csv")
    res = {}
    for case, d in [("PV only", pv), ("PV + battery", bat)]:
        for label, thr in [("main (min load 19.5%)", 0.195), ("no minimum load", 0.0)]:
            r = run(d.PElec_kW.values, R, thr); res[(case, label)] = r
            rows.append(dict(rating_kW=R, case=case, basis=label, H2_kg=round(r["kg"], 1), mean_H2_kg_per_h_when_on=round(r["kg"]/max(r["hours_on"], 1), 3),
                             electrolyzer_energy_kWh=round(r["E"]), kWh_per_kg=round(r["E"]/r["kg"], 2), capacity_factor_pct=round(r["cf"], 1),
                             hours_on=r["hours_on"], starts=r["starts"], mean_load_pct_when_on=round(r["load"], 1),
                             wasted_above_cap_kWh=round(r["above_cap"]), wasted_below_min_kWh=round(r["below_min"])))
    a, b = res[("PV only", "main (min load 19.5%)")], res[("PV + battery", "main (min load 19.5%)")]
    sa, sb = a["E"]/a["kg"], b["E"]/b["kg"]; ex = b["kg"]-a["kg"]; en = (b["E"]-a["E"])/sa
    dec.append(dict(rating_kW=R, extra_H2_kg=round(ex, 1), gain_pct=round(100*ex/a["kg"], 1), from_more_energy_kg=round(en, 1), from_efficiency_kg=round(ex-en, 1),
                    share_energy_pct=round(100*en/ex), share_efficiency_pct=round(100*(ex-en)/ex), PV_only_kWh_per_kg=round(sa, 2), battery_kWh_per_kg=round(sb, 2)))
pd.DataFrame(rows).to_csv(f"{out}/table_yearly_results.csv", index=False); pd.DataFrame(dec).to_csv(f"{out}/table_battery_gain_split.csv", index=False)
print(pd.DataFrame(rows)[lambda x: x.basis.str.startswith("main")].to_string(index=False)); print(pd.DataFrame(dec).to_string(index=False))
print("PV peak kW, year:", pv.PSolar_kW.abs().max().round(1), " PV energy kWh:", pv.PSolar_kW.abs().clip(0).sum().round())
