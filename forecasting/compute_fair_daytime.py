"""Daytime (GHI > 20 W/m2 at the target hour) and all-hour RMSE for the fair baselines, plus a single combined table.
Usage: python compute_fair_daytime.py <step14 folder>"""
import sys, os, numpy as np, pandas as pd
base = sys.argv[1]; sys.path.insert(0, base); import forecast_step10 as f
d, h2, X = f.load(os.path.join(base, "input_B100.csv"))
P = np.load(os.path.join(base, "predictions.npz")); B = np.load(os.path.join(base, "predictions_baselines_fair.npz"))
Y = np.concatenate([P[f"truth|{m}"] for m in f.TEST_MONTHS])
D = np.concatenate([np.stack([d.GHI_Wm2.values[t+1:t+1+f.H] > 20 for t in f.origins(d, m)[2]]) for m in f.TEST_MONTHS])
rows = []
for key in B.files:
    name, inputs = key.split("|"); p = B[key]
    for hz, c in [("1 h", [0]), ("24 h", [23]), ("1-24 h", list(range(24)))]:
        for hours in ["all", "daytime"]:
            m = np.ones_like(D[:, c]) if hours == "all" else D[:, c]
            e = p[:, c][m] - Y[:, c][m]; y = Y[:, c][m]
            rows.append(dict(model=name, inputs=inputs, horizon=hz, hours=hours, seeds=1, RMSE_kg=np.sqrt((e**2).mean()),
                             RMSE_sd=0.0, MAE_kg=np.abs(e).mean(), R2=1 - (e**2).sum()/((y - y.mean())**2).sum()))
fair = pd.DataFrame(rows)
nets = pd.read_csv(os.path.join(base, "metrics.csv")); nets = nets[nets.model.isin(["LSTM", "GRU", "Transformer"])]
out = pd.concat([nets, fair]); out.to_csv(os.path.join(base, "metrics_all_models_fair.csv"), index=False)
t = out[out.horizon.isin(["1 h", "24 h"]) & (out.inputs == "full")].pivot_table(index="model", columns=["horizon", "hours"], values="RMSE_kg")
print(t.round(3).to_string())
