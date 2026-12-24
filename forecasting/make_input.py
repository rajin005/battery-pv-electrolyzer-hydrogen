"""Forecasting input from the simulated 100 kW, 7000 Ah case: hourly stack hydrogen (PEM model), kept as a monthly running total.
Usage: python make_input.py <data/hourly_2025> <electrolyzer folder> <output csv>"""
import sys, numpy as np, pandas as pd
hd, pemdir, out = sys.argv[1:4]; sys.path.insert(0, pemdir); import pem_model as pem
b = pd.read_csv(f"{hd}/B100.csv"); P = np.minimum(b.PElec_kW.values, 100.0); u = np.where(P >= 19.5, P, 0.0)
kg = np.where(u > 0, pem.kg_from_power(u, 100.0), 0.0)
b["H2_month_kg"] = pd.Series(kg).groupby(b.month.values).cumsum().values
b.to_csv(out, index=False); print("annual hydrogen, 100 kW with battery (kg):", round(kg.sum(), 1))
