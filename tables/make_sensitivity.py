"""Hydrogen for both cases at other stack temperatures and rated current densities (2025).
Usage: python make_sensitivity.py <data/hourly_2025> <electrolyzer folder> <output folder>"""
import sys, numpy as np, pandas as pd
hd, pemdir, out = sys.argv[1:4]; sys.path.insert(0, pemdir); import pem_model as pem
rows = []
for T_C in (80, 60):
    for j in (1.0, 1.5, 2.0):
        for system in ("PV only", "PV+battery"):
            for R in (60, 80, 100, 140):
                f = "PVonly" if system == "PV only" else f"B{R:03d}"
                P = np.minimum(pd.read_csv(f"{hd}/{f}.csv").PElec_kW.values, R)
                a = pem.kg_from_power(P, R, j, T_C + 273.15); on = P >= 0.195*R; k = a[on].sum()
                rows.append(dict(T_C=T_C, j_rated=j, rating_kW=R, system=system, H2_all_kg=a.sum(), H2_above_min_kg=k, mean_kWh_per_kg=P.sum()/a.sum()))
pd.DataFrame(rows).to_csv(f"{out}/pem_temperature_current_sensitivity.csv", index=False); print(len(rows), "rows written")
