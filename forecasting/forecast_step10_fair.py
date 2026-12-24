"""Fairness check: baselines fitted on exactly the same training hours as the networks (no validation fortnight).
Usage: python forecast_step10_fair.py <step10 folder>"""
import sys, os, numpy as np, pandas as pd
base = sys.argv[1]; sys.path.insert(0, base)
import forecast_step10 as f
src = open(os.path.join(base, "forecast_step10.py")).read()
start = src.index("def baselines("); end = src.index("def dm_test(")
body = src[start:end].replace("trva = np.arange(tr[0], va[-1]+1)", "trva = tr").replace("s[:va[-1]+H+1]", "s[:tr[-1]+H+1]")
assert body.count("trva = tr") == 1 and "s[:tr[-1]+H+1]" in body
exec(body, f.__dict__)
path = os.path.join(base, "input_B100.csv"); d, h2, X = f.load(path)
P = dict(np.load(os.path.join(base, "predictions.npz")))
Y = np.concatenate([P[f"truth|{m}"] for m in f.TEST_MONTHS])
B = {}
for m in f.TEST_MONTHS:
    for k, v in f.baselines(path, m).items(): B.setdefault(k, []).append(v)
B = {k: np.concatenate(v) for k, v in B.items()}
rows, dm = [], []
for (name, inputs), p in B.items():
    for hz, c in [("1 h", [0]), ("24 h", [23]), ("1-24 h", list(range(24)))]:
        e = p[:, c] - Y[:, c]
        rows.append(dict(model=name, inputs=inputs, horizon=hz, RMSE_kg=np.sqrt((e**2).mean()), MAE_kg=np.abs(e).mean()))
for nn_name in ["LSTM", "GRU", "Transformer"]:
    sq = np.mean([(np.concatenate([P[f"{nn_name}|full|{m}|{s}"] for m in f.TEST_MONTHS]) - Y)**2 for s in f.SEEDS], axis=0)
    for (name, inputs), p in B.items():
        if inputs != "full": continue
        for h in [1, 24]:
            st, pv = f.dm_test(sq[:, h-1], ((p-Y)**2)[:, h-1], lag=max(h-1, 24))
            dm.append(dict(model=nn_name, against=name, horizon_h=h, DM_stat=st, p_value=pv))
pd.DataFrame(rows).to_csv(os.path.join(base, "metrics_baselines_fair.csv"), index=False)
pd.DataFrame(dm).to_csv(os.path.join(base, "dm_tests_fair.csv"), index=False)
np.savez_compressed(os.path.join(base, "predictions_baselines_fair.npz"), **{"|".join(k): v.astype(np.float32) for k, v in B.items()})
print(pd.DataFrame(rows).round(4).to_string(index=False)); print(pd.DataFrame(dm).round(4).to_string(index=False))
