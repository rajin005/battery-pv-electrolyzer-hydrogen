"""Item 1: honest forecast metrics. RMSE, MAE, skill scores against persistence, hour-of-day climatology and a 7-day same-hour mean,
daytime-only scores, anomaly R2, and Diebold-Mariano tests against climatology. No retraining: reads saved predictions.
Usage: python item1_metrics.py <step14 folder> <out folder>
Climatology and 7-day mean are built only from data available at forecast time (climatology: hours before the 14-day validation block of each fold)."""
import sys, os, numpy as np, pandas as pd
base, out = sys.argv[1], sys.argv[2]; sys.path.insert(0, base); import forecast_step10 as f
d, h2, X = f.load(os.path.join(base, "input_B100.csv"))
P = np.load(os.path.join(base, "predictions.npz")); B = np.load(os.path.join(base, "predictions_baselines_fair.npz"))
hour = d.hour.values if "hour" in d else None
Y, DAY, CLIM, WK = [], [], [], []
for m in f.TEST_MONTHS:
    tr, va, te = f.origins(d, m)
    val0 = va[0] + 1 - 0   # first validation target hour block starts near here; climatology uses hours strictly before val0-H
    cut = tr[-1] + f.H + 1  # last hour the fair training set may use
    hrs = d.hour.values
    clim = np.array([h2[:cut][hrs[:cut] == k].mean() for k in range(24)])
    for t in te:
        idx = np.arange(t+1, t+1+f.H)
        DAY.append(d.GHI_Wm2.values[idx] > 20); CLIM.append(clim[hrs[idx]])
        WK.append(np.array([np.mean([h2[j-24*k] for k in range(1, 8)]) for j in idx]))
Y = np.concatenate([P[f"truth|{m}"] for m in f.TEST_MONTHS]); DAY = np.array(DAY); CLIM = np.array(CLIM); WK = np.array(WK)
assert Y.shape == DAY.shape == CLIM.shape, (Y.shape, DAY.shape, CLIM.shape)
preds = {}  # (model, inputs) -> list of arrays (one per seed) over all test origins
for k in B.files:
    n, i = k.split("|"); preds[(n, i)] = [B[k]]
preds[("Climatology (hour-of-day mean)", "full")] = [CLIM]; preds[("7-day same-hour mean", "full")] = [WK]
for n in ["LSTM", "GRU", "Transformer"]:
    for i in ["full", "no past H2"]:
        seeds = []
        for s in range(5):
            seeds.append(np.concatenate([P[f"{n}|{i}|{m}|{s}"] for m in f.TEST_MONTHS]))
        preds[(n, i)] = seeds
def rmse(e): return float(np.sqrt((e**2).mean()))
rows = []
for (n, i), L in preds.items():
    for hz, c in [("1 h", [0]), ("24 h", [23]), ("1-24 h", list(range(24)))]:
        for hours in ["all", "daytime"]:
            msk = np.ones_like(DAY[:, c]) if hours == "all" else DAY[:, c]
            y = Y[:, c][msk]
            r = [rmse(p[:, c][msk] - y) for p in L]; a = [float(np.abs(p[:, c][msk] - y).mean()) for p in L]
            ref = {}
            for rn, rp in [("persist", B["Persistence|full"]), ("clim", CLIM), ("wk7", WK)]:
                ref[rn] = rmse(rp[:, c][msk] - y)
            r2 = [1 - ((p[:, c][msk]-y)**2).sum()/((y-y.mean())**2).sum() for p in L]
            rows.append(dict(model=n, inputs=i, horizon=hz, hours=hours, n_seeds=len(L), RMSE_kg=np.mean(r), RMSE_sd=np.std(r), MAE_kg=np.mean(a),
                             skill_vs_persistence=1-np.mean(r)/ref["persist"], skill_vs_climatology=1-np.mean(r)/ref["clim"], skill_vs_7day=1-np.mean(r)/ref["wk7"],
                             R2_raw=np.mean(r2), RMSE_climatology=ref["clim"], target_sd_kg=float(y.std())))
M = pd.DataFrame(rows); M.to_csv(os.path.join(out, "item1_metrics_full.csv"), index=False)
# Diebold-Mariano vs climatology (networks: mean of the 5 seeds' forecasts)
dm = []
for (n, i), L in preds.items():
    if n.startswith(("Climat", "7-day")) or i != "full": continue
    p = np.mean(L, axis=0)
    for hz, c in [("1 h", 0), ("24 h", 23)]:
        e1 = (p[:, c] - Y[:, c])**2; e2 = (CLIM[:, c] - Y[:, c])**2  # dm_test works on squared errors
        res = f.dm_test(e1, e2, max(c, 24))
        dm.append(dict(model=n, horizon=hz, **({"stat": res[0], "p": res[1]} if isinstance(res, (tuple, list)) else dict(res))))
pd.DataFrame(dm).to_csv(os.path.join(out, "item1_dm_vs_climatology.csv"), index=False)
pd.set_option("display.width", 250)
sel = M[(M.inputs == "full") & M.horizon.isin(["1 h", "24 h"])]
print(sel.pivot_table(index="model", columns=["horizon", "hours"], values="RMSE_kg").round(3).to_string())
print(sel.pivot_table(index="model", columns=["horizon", "hours"], values="skill_vs_climatology").round(3).to_string())
print(sel.pivot_table(index="model", columns=["horizon", "hours"], values="skill_vs_persistence").round(3).to_string())
print(sel.pivot_table(index="model", columns=["horizon", "hours"], values="R2_raw").round(3).to_string())
print(pd.read_csv(os.path.join(out, "item1_dm_vs_climatology.csv")).round(4).to_string(index=False))
print("target sd all/day (kg/h):", Y.std().round(3), Y[DAY].std().round(3))
