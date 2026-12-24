"""Step 11: feature importance, correlations on differenced series, ML figures, model table.
Usage: python forecast_step11.py <step10 folder> <output folder>
Retrains the Transformer with the step 10 seeds (and saves the weights), then checks it reproduces step 10."""
import sys, os, numpy as np, pandas as pd, torch, torch.nn as nn, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

NAMES = ["past H2", "sunlight (GHI)", "battery SOC", "hour of day", "day of year"]
GROUPS = [[0], [1], [2], [3, 4], [5, 6]]

def importance(predict, Xte, Yte, rng):
    """rise in RMSE (kg) at 1 h and 24 h when one input's whole 48 h history is swapped between test cases"""
    rmse = lambda p: np.sqrt(((p - Yte)**2).mean(0))[[0, 23]]
    base = rmse(predict(Xte)); out = np.zeros((len(GROUPS), 2))
    for g, cols in enumerate(GROUPS):
        for r in range(5):
            Xp = Xte.copy(); Xp[:, :, cols] = Xte[rng.permutation(len(Xte))][:, :, cols]
            out[g] += (rmse(predict(Xp)) - base)/5
    return out

def job(a):
    base, month, seed, out = a
    sys.path.insert(0, base); import forecast_step10 as f
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    d, h2, X = f.load(os.path.join(base, "input_B100.csv"))
    tr, va, te = f.origins(d, month); Z, mu, sd = f.scale(X, tr[-1]+1); y = (h2-mu[0])/sd[0]
    W = lambda i: torch.from_numpy(f.windows(Z, i)); T = lambda i: torch.from_numpy(np.stack([y[t+1:t+25] for t in i]))
    Xtr, Ytr, Xva, Yva = W(tr), T(tr), W(va), T(va)
    model = f.make("Transformer", 7); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    best, state, wait = 1e9, None, 0
    for epoch in range(60):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            b = perm[i:i+128]; opt.zero_grad(); loss = ((model(Xtr[b])-Ytr[b])**2).mean(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad(): v = ((model(Xva)-Yva)**2).mean().item()
        if v < best-1e-5: best, state, wait = v, {k: p.clone() for k, p in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= 8: break
    model.load_state_dict(state); model.eval()
    torch.save(state, os.path.join(out, "weights", f"transformer_m{month:02d}_s{seed}.pt"))
    def predict(A):
        with torch.no_grad(): return np.clip(model(torch.from_numpy(A)).numpy()*sd[0]+mu[0], 0, None)
    Xte = f.windows(Z, te); Yte = np.stack([h2[t+1:t+25] for t in te])
    saved = np.load(os.path.join(base, "predictions.npz"))[f"Transformer|full|{month}|{seed}"]
    gap = float(np.abs(predict(Xte)-saved).max())
    return month, seed, importance(predict, Xte, Yte, np.random.default_rng(seed)), gap

if __name__ == "__main__":
    base, out = sys.argv[1], sys.argv[2]; os.makedirs(os.path.join(out, "weights"), exist_ok=True)
    sys.path.insert(0, base); import forecast_step10 as f
    d, h2, X = f.load(os.path.join(base, "input_B100.csv"))
    with ProcessPoolExecutor(max_workers=2) as ex:
        res = list(ex.map(job, [(base, m, s, out) for m in f.TEST_MONTHS for s in f.SEEDS]))
    print("largest difference from step 10 predictions (kg):", round(max(r[3] for r in res), 6))
    imp = {"Transformer": np.mean([r[2] for r in res], axis=0)}
    for name in ["Ridge", "Random forest"]:
        acc = []
        for m in f.TEST_MONTHS:
            tr, va, te = f.origins(d, m); Z = f.scale(X, tr[-1]+1)[0]
            A = f.windows(Z, tr).reshape(len(tr), -1); Y = np.stack([h2[t+1:t+25] for t in tr])
            mdl = Ridge(alpha=1.0) if name == "Ridge" else RandomForestRegressor(n_estimators=60, min_samples_leaf=5, max_features=0.33, random_state=0, n_jobs=2)
            mdl.fit(A, Y)
            pred = lambda B, mdl=mdl: np.clip(mdl.predict(B.reshape(len(B), -1)), 0, None)
            acc.append(importance(pred, f.windows(Z, te), np.stack([h2[t+1:t+25] for t in te]), np.random.default_rng(0)))
        imp[name] = np.mean(acc, axis=0)
    it = pd.DataFrame([dict(model=m, input=NAMES[g], horizon_h=h, rmse_increase_kg=v[g, j]) for m, v in imp.items() for g in range(5) for j, h in enumerate([1, 24])])
    it.to_csv(os.path.join(out, "permutation_importance.csv"), index=False)
    # correlations: levels and first differences
    c = pd.DataFrame({"H2": h2, "GHI": d.GHI_Wm2, "SOC": d.SOC_pct, "PV_kW": d.PSolar_kW, "battery_kW": d.PStorage_kW})
    pd.concat({"levels": c.corr().H2, "first differences": c.diff().dropna().corr().H2}, axis=1).to_csv(os.path.join(out, "correlations.csv"))
    # error against horizon
    P = dict(np.load(os.path.join(base, "predictions.npz"))); B = dict(np.load(os.path.join(base, "predictions_baselines_fair.npz")))
    Y = np.concatenate([P[f"truth|{m}"] for m in f.TEST_MONTHS])
    preds = {k: [np.concatenate([P[f"{k}|full|{m}|{s}"] for m in f.TEST_MONTHS]) for s in f.SEEDS] for k in ["LSTM", "GRU", "Transformer"]}
    preds.update({k: [B[f"{k}|full"]] for k in ["Persistence", "Ridge", "Random forest", "SARIMA"]})
    hz = pd.DataFrame({k: np.mean([np.sqrt(((p-Y)**2).mean(0)) for p in v], axis=0) for k, v in preds.items()}, index=np.arange(1, 25))
    hz.index.name = "horizon_h"; hz.to_csv(os.path.join(out, "rmse_by_horizon.csv"))
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    st = {"Persistence": ("#999999", ":"), "SARIMA": ("#CC79A7", "-."), "Ridge": ("#E69F00", "-."), "Random forest": ("#000000", "-"),
          "LSTM": ("#56B4E9", "--"), "GRU": ("#009E73", "--"), "Transformer": ("#D55E00", "-")}
    fig, ax = plt.subplots(figsize=(5, 3))
    for k, (col, ls) in st.items(): ax.plot(hz.index, hz[k], color=col, ls=ls, label=k)
    ax.set_xlabel("Forecast horizon (h)"); ax.set_ylabel("RMSE (kg of H2 per hour)"); ax.set_ylim(0, 1.05); ax.legend(ncol=3, loc="upper center")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_rmse_horizon.png"), dpi=400); plt.close(fig)
    # one week of September, shown for both horizons
    ms = f.TEST_MONTHS; offs = np.cumsum([0]+[len(P[f"truth|{m}"]) for m in ms]); a = offs[ms.index(9)]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 3.8), sharex=True)
    for axis, h, letter in zip(ax, [1, 24], "ab"):
        idx = np.arange(a, a+168) + 24 - h          # same target hours in both panels
        t = np.arange(168)/24 + 1
        axis.plot(t, Y[idx, h-1], color="#000000", lw=1.6, label="Simulated")
        axis.plot(t, np.mean([p[idx, h-1] for p in preds["Transformer"]], axis=0), color="#D55E00", label="Transformer")
        axis.plot(t, preds["Random forest"][0][idx, h-1], color="#0072B2", ls="--", label="Random forest")
        axis.set_ylabel("H2 (kg per hour)"); axis.set_title(f"{h} h ahead", loc="left"); axis.text(-0.08, 1.04, letter, transform=axis.transAxes, fontweight="bold")
    ax[0].set_ylim(0, 2.2); ax[0].legend(ncol=3, loc="upper right"); ax[1].set_xlabel("Days from start of the plotted week (September test month)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_forecast_week.png"), dpi=400); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for axis, h, letter in zip(ax, [1, 24], "ab"):
        for i, (m, col, hatch) in enumerate([("Transformer", "#D55E00", ""), ("Random forest", "#0072B2", "//"), ("Ridge", "#E69F00", "..")]):
            v = it[(it.model == m) & (it.horizon_h == h)].rmse_increase_kg.values
            axis.barh(np.arange(5)+(i-1)*0.27, v, 0.27, color=col, hatch=hatch, label=m)
        axis.set_yticks(range(5), NAMES); axis.set_title(f"{h} h ahead", loc="left"); axis.set_xlabel("Rise in RMSE when shuffled (kg)")
        axis.text(-0.04, 1.04, letter, transform=axis.transAxes, fontweight="bold")
    ax[0].invert_yaxis(); ax[1].legend(loc="lower right"); fig.tight_layout(); fig.savefig(os.path.join(out, "fig_importance.png"), dpi=400); plt.close(fig)
    tl = pd.read_csv(os.path.join(base, "training_log.csv")).groupby("model")[["params", "epochs", "seconds"]].mean().round(1)
    desc = {"LSTM": "1 layer, 40 units, linear output of 24 hours", "GRU": "1 layer, 47 units, linear output of 24 hours",
            "Transformer": "1 encoder layer, width 32, 2 heads, feed-forward 48, dropout 0.1, sinusoidal positions, last time step to 24 outputs"}
    tl["architecture"] = [desc[m] for m in tl.index]
    tl["training"] = "Adam 0.003, batch 128, gradient clip 1, max 60 epochs, patience 8, 5 seeds"
    extra = pd.DataFrame({"architecture": ["last value repeated", "value 24 h earlier", "alpha 1.0 on the flattened 48 h x 7 inputs",
        "60 trees, min leaf 5, max features 0.33", "order (2,0,1)x(1,1,1,24), past H2 only"]}, index=["Persistence", "Same hour yesterday", "Ridge", "Random forest", "SARIMA"])
    pd.concat([tl, extra]).rename_axis("model").to_csv(os.path.join(out, "model_table.csv"))
    print(it.pivot_table(index="input", columns=["model", "horizon_h"], values="rmse_increase_kg").round(3).to_string())
    print(pd.read_csv(os.path.join(out, "correlations.csv")).round(3).to_string(index=False))
    print(hz.loc[[1, 3, 6, 12, 24]].round(3).to_string())
