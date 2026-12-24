"""Item 5b: out-of-year test. Forecasters trained on 2025 only (saved fold-11 files, no retraining) are applied to the 2024 simulation
(MATLAB step 12, 100 kW, 7000 Ah, NASA POWER 2024 weather). Nothing from 2024 is used for fitting, scaling or tuning.
Usage: python item5b_out_of_year_2024.py <step14 folder> <step16 models folder> <step12 hourly folder> <out folder>
Hydrogen target for 2024 is built exactly as for 2025: PElec from MATLAB, hours at or above 19.5 % of rating counted, PEM model at 80 C, 1.5 A/cm2.
Climatology (hour-of-day mean) comes from the 2025 training hours of fold 11, so it is also out-of-year. The 7-day same-hour mean uses 2024 history only."""
import sys, os, json
import numpy as np, pandas as pd, torch, joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX
base, md, hd, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, base); import forecast_step10 as f
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(base)), "step13_pem"))
torch.set_num_threads(2)
L, H, M = f.L, f.H, 11

# ---- 2024 hydrogen series in the same layout as input_B100.csv (cumulative monthly hydrogen column)
import pem_model as pem
b = pd.read_csv(os.path.join(hd, "B100.csv")); assert len(b) == 8760
P = np.minimum(b.PElec_kW.values, 100.0); u = np.where(P >= 19.5, P, 0.0)
kg = np.where(u > 0, pem.kg_from_power(u, 100.0, 1.5, 353.15), 0.0)
b["H2_month_kg"] = pd.Series(kg).groupby(b.month.values).cumsum().values
b.to_csv(os.path.join(out, "input_B100_2024.csv"), index=False)
d24, h24, X24 = f.load(os.path.join(out, "input_B100_2024.csv"))
d25, h25, X25 = f.load(os.path.join(base, "input_B100.csv"))
print("2024 hydrogen kg:", round(float(h24.sum()), 1), "| 2025 hydrogen kg:", round(float(h25.sum()), 1))

# ---- origins: every hour with a full 48 h history and 24 h of targets inside the year
te = np.arange(L-1, 8760-H)
Y = np.stack([h24[t+1:t+1+H] for t in te])
DAY = np.stack([d24.GHI_Wm2.values[t+1:t+1+H] > 20 for t in te])
mon = d24.month.values[te+1]
hrs = d24.hour.values

# ---- references
tr25, _, _ = f.origins(d25, M); cut = tr25[-1] + H + 1
clim = np.array([h25[:cut][d25.hour.values[:cut] == k].mean() for k in range(24)])      # 2025 training hours only
CLIM = np.stack([clim[hrs[t+1:t+1+H]] for t in te])
WK = np.stack([[np.mean([h24[j-24*k] for k in range(1, 8)]) for j in range(t+1, t+1+H)] for t in te])
preds = {("Climatology (2025 hour-of-day mean)", "full"): [CLIM], ("7-day same-hour mean", "full"): [WK],
         ("Persistence", "full"): [np.repeat(h24[te][:, None], H, 1)],
         ("Same hour yesterday", "full"): [np.stack([h24[t+1-24:t+1] for t in te])]}

# ---- saved 2025 models (fold 11 = most training data), inputs = full
sc = json.load(open(os.path.join(md, "scalers.json")))["by_test_month"][str(M)]
mu = np.array(sc["mean"], np.float32); sd = np.array(sc["std"], np.float32)
Z = (X24 - mu)/sd; W = f.windows(Z, te)
for k in ["LSTM", "GRU", "Transformer"]:
    L_ = []
    for s in f.SEEDS:
        model = f.make(k, 7)
        model.load_state_dict(torch.load(os.path.join(md, f"{k}_full_m{M:02d}_s{s}.pt"), weights_only=True)); model.eval()
        with torch.no_grad(): L_.append(np.clip(model(torch.from_numpy(W)).numpy()*sd[0] + mu[0], 0, None))
    preds[(k, "full")] = L_
for label, k in [("Ridge", "Ridge"), ("RandomForest", "Random forest")]:
    mdl = joblib.load(os.path.join(md, f"{label}_full_m{M:02d}.joblib"))     # our own project files
    preds[(k, "full")] = [np.clip(mdl.predict(W.reshape(len(te), -1)), 0, None)]
j = json.load(open(os.path.join(md, f"SARIMA_m{M:02d}.json")))
full = SARIMAX(h24.astype(float), order=tuple(j["order"]), seasonal_order=tuple(j["seasonal_order"])).smooth(j["params"])
Zm, Tm = full.model.ssm["design"], full.model.ssm["transition"]; a = full.predicted_state[:, te+1]
ps, Mx = np.zeros((len(te), H)), np.eye(Tm.shape[0])
for k in range(H):
    ps[:, k] = (Zm @ Mx @ a)[0]; Mx = Tm @ Mx
preds[("SARIMA", "full")] = [np.clip(ps, 0, None)]
np.savez_compressed(os.path.join(out, "predictions_2024.npz"), truth=Y.astype(np.float32), origins=te,
                    **{"|".join(k): np.mean(v, 0).astype(np.float32) for k, v in preds.items()})

# ---- metrics
def rmse(e): return float(np.sqrt((e**2).mean()))
rows, sets = [], {"full year 2024": np.ones(len(te), bool), "months 5,7,9,11 only": np.isin(mon, [5, 7, 9, 11])}
for sname, sm in sets.items():
    for (n, i), Ls in preds.items():
        for hz, c in [("1 h", [0]), ("24 h", [23]), ("1-24 h", list(range(24)))]:
            for hours in ["all", "daytime"]:
                msk = np.ones_like(DAY[sm][:, c]) if hours == "all" else DAY[sm][:, c]
                y = Y[sm][:, c][msk]
                r = [rmse(p[sm][:, c][msk] - y) for p in Ls]; mae = [float(np.abs(p[sm][:, c][msk] - y).mean()) for p in Ls]
                rc = rmse(CLIM[sm][:, c][msk] - y); rp = rmse(preds[("Persistence", "full")][0][sm][:, c][msk] - y)
                rows.append(dict(test_set=sname, model=n, horizon=hz, hours=hours, n_seeds=len(Ls), n_origins=int(sm.sum()),
                                 RMSE_kg=np.mean(r), RMSE_sd=np.std(r), MAE_kg=np.mean(mae),
                                 skill_vs_climatology=1-np.mean(r)/rc, skill_vs_persistence=1-np.mean(r)/rp, RMSE_climatology=rc, target_sd_kg=float(y.std())))
Mt = pd.DataFrame(rows); Mt.to_csv(os.path.join(out, "item5b_metrics_2024.csv"), index=False)
dm = []
for (n, i), Ls in preds.items():
    if n.startswith(("Climat", "7-day")): continue
    p = np.mean(Ls, axis=0)
    for hz, c in [("1 h", 0), ("24 h", 23)]:
        st, pv = f.dm_test((p[:, c]-Y[:, c])**2, (CLIM[:, c]-Y[:, c])**2, max(c, 24))
        dm.append(dict(model=n, horizon=hz, DM_stat_vs_climatology=st, p_value=pv))
pd.DataFrame(dm).to_csv(os.path.join(out, "item5b_dm_vs_climatology_2024.csv"), index=False)
pd.set_option("display.width", 250)
for sname in sets:
    s = Mt[(Mt.test_set == sname) & (Mt.hours == "all") & Mt.horizon.isin(["1 h", "24 h"])]
    print("\n==", sname, "| origins", int(s.n_origins.iloc[0]), "| all hours")
    print(s.pivot_table(index="model", columns="horizon", values=["RMSE_kg", "skill_vs_climatology"]).round(3).to_string())
print("\nDM vs 2025 climatology (squared errors, Newey-West):"); print(pd.DataFrame(dm).round(4).to_string(index=False))
