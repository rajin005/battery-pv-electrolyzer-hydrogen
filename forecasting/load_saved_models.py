"""Loads every saved model file, predicts its test month and compares with the step 10 predictions.
Usage: python load_saved_models.py <step10 folder> <step12 folder>"""
import sys, os, json, numpy as np, pandas as pd, torch, joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
base, out = sys.argv[1], sys.argv[2]; md = os.path.join(out, "models"); sys.path.insert(0, base); import forecast_step10 as f
torch.set_num_threads(1)
d, h2, X = f.load(os.path.join(base, "input_B100.csv"))
P = dict(np.load(os.path.join(base, "predictions.npz"))); B = dict(np.load(os.path.join(base, "predictions_baselines_fair.npz")))
sc = json.load(open(os.path.join(md, "scalers.json")))["by_test_month"]
rows, parts = [], {}
def cols(inputs): return list(range(7)) if inputs == "full" else list(range(1, 7))
for m in f.TEST_MONTHS:
    tr, va, te = f.origins(d, m); mu = np.array(sc[str(m)]["mean"], np.float32); sd = np.array(sc[str(m)]["std"], np.float32)
    Z = (X - mu)/sd
    for inputs in ["full", "no past H2"]:
        it = inputs.replace(" ", "-"); W = f.windows(Z[:, cols(inputs)], te)
        for k in ["LSTM", "GRU", "Transformer"]:
            for s in f.SEEDS:
                name = f"{k}_{it}_m{m:02d}_s{s}.pt"; model = f.make(k, len(cols(inputs)))
                model.load_state_dict(torch.load(os.path.join(md, name), weights_only=True)); model.eval()
                with torch.no_grad(): p = np.clip(model(torch.from_numpy(W)).numpy()*sd[0] + mu[0], 0, None)
                rows.append((name, float(np.abs(p - P[f"{k}|{inputs}|{m}|{s}"]).max())))
        for label, k in [("Ridge", "Ridge"), ("RandomForest", "Random forest")]:
            name = f"{label}_{it}_m{m:02d}.joblib"
            p = np.clip(joblib.load(os.path.join(md, name)).predict(W.reshape(len(te), -1)), 0, None)
            parts.setdefault((k, inputs), []).append((name, p))
    j = json.load(open(os.path.join(md, f"SARIMA_m{m:02d}.json")))
    full = SARIMAX(h2.astype(float), order=tuple(j["order"]), seasonal_order=tuple(j["seasonal_order"])).smooth(j["params"])
    Zm, Tm = full.model.ssm["design"], full.model.ssm["transition"]; a = full.predicted_state[:, te+1]
    p, M = np.zeros((len(te), 24)), np.eye(Tm.shape[0])
    for k in range(24):
        p[:, k] = (Zm @ M @ a)[0]; M = Tm @ M
    parts.setdefault(("SARIMA", "full"), []).append((f"SARIMA_m{m:02d}.json", np.clip(p, 0, None)))
for (k, inputs), L_ in parts.items():
    saved, i = B[f"{k}|{inputs}"], 0
    for name, p in L_:
        rows.append((name, float(np.abs(p - saved[i:i+len(p)]).max()))); i += len(p)
r = pd.DataFrame(rows, columns=["file", "max_difference_kg"]); r.to_csv(os.path.join(out, "reload_check.csv"), index=False)
r["kind"] = r.file.str.split("_").str[0]
print(r.groupby("kind").max_difference_kg.agg(["count", "max"]).to_string())
