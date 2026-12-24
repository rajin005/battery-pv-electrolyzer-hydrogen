"""Items 1b and 4: input ablation (state inputs) and equal-budget tuning of every model family.
Usage: python item1b_4_ablation_tuning.py <step14 folder> <out folder>
Rules kept from step 10: past 48 h in, next 24 h out, test months 5/7/9/11, train = earlier months only, validation = last 14 days before the test month,
scaler fitted on training only, 5 seeds for networks. Tuning uses ONLY the validation block of each fold; the test month is never used to choose anything.
Stages are checkpointed in <out>/ckpt_*.pkl so a restart resumes."""
import sys, os, time, pickle, itertools
import numpy as np, pandas as pd, torch
from concurrent.futures import ProcessPoolExecutor
base, out = sys.argv[1], sys.argv[2]; sys.path.insert(0, base)
import forecast_step10 as f
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
PATH = os.path.join(base, "input_B100.csv"); L, H, M4 = f.L, f.H, f.TEST_MONTHS
VARS = {"full": [0, 1, 2, 3, 4, 5, 6], "no past H2": [1, 2, 3, 4, 5, 6], "no SOC": [0, 1, 3, 4, 5, 6], "weather+calendar only": [1, 3, 4, 5, 6]}
LR = [1e-3, 3e-3]
GRID = {"LSTM": [dict(hid=h, lr=l) for h in (20, 40, 80) for l in LR],
        "GRU": [dict(hid=h, lr=l) for h in (24, 47, 94) for l in LR],
        "Transformer": [dict(d=d, lr=l) for d in (16, 32, 64) for l in LR]}
DEFAULT = {"LSTM": dict(hid=40, lr=3e-3), "GRU": dict(hid=47, lr=3e-3), "Transformer": dict(d=32, lr=3e-3)}

def train(job):
    kind, vname, month, seed, hp, tag = job
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    d, h2, X = f.load(PATH); tr, va, te = f.origins(d, month)
    Z, mu, sd = f.scale(X, tr[-1] + 1); y = (h2 - mu[0]) / sd[0]; cols = VARS[vname]
    W = lambda idx: torch.from_numpy(f.windows(Z[:, cols], idx))
    T = lambda idx: torch.from_numpy(np.stack([y[t+1:t+1+H] for t in idx]))
    Xtr, Ytr, Xva, Yva = W(tr), T(tr), W(va), T(va)
    nin = len(cols)
    model = f.Trans(nin, hp["d"]) if kind == "Transformer" else f.Rec(kind, nin, hp["hid"])
    opt = torch.optim.Adam(model.parameters(), lr=hp["lr"]); best, state, wait, t0 = 1e9, None, 0, time.time()
    for epoch in range(60):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            b = perm[i:i+128]; opt.zero_grad(); loss = ((model(Xtr[b]) - Ytr[b])**2).mean(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad(): v = ((model(Xva) - Yva)**2).mean().item()
        if v < best - 1e-5: best, state, wait = v, {k: p.clone() for k, p in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= 8: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): pred = model(W(te)).numpy() * sd[0] + mu[0]
    return dict(kind=kind, variant=vname, month=month, seed=seed, hp=hp, tag=tag, val_mse=best, epochs=epoch+1, sec=round(time.time()-t0, 1)), np.clip(pred, 0, None)

def run_jobs(jobs, name):
    ck = os.path.join(out, f"ckpt_{name}.pkl")
    if os.path.exists(ck): return pickle.load(open(ck, "rb"))
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for n, r in enumerate(ex.map(train, jobs), 1):
            res.append(r)
            if n % 10 == 0: print(f"[{name}] {n}/{len(jobs)} {time.time()-t0:.0f}s", flush=True)
    pickle.dump(res, open(ck, "wb")); return res

d, h2, X = f.load(PATH)
P = np.load(os.path.join(base, "predictions.npz")); Y = np.concatenate([P[f"truth|{m}"] for m in M4])
tes = {m: f.origins(d, m)[2] for m in M4}
DAY = np.concatenate([np.stack([d.GHI_Wm2.values[t+1:t+1+H] > 20 for t in tes[m]]) for m in M4])
CLIM = []
for m in M4:
    tr = f.origins(d, m)[0]; cut = tr[-1] + H + 1; hrs = d.hour.values
    c = np.array([h2[:cut][hrs[:cut] == k].mean() for k in range(24)])
    CLIM += [c[hrs[np.arange(t+1, t+1+H)]] for t in tes[m]]
CLIM = np.array(CLIM)

def metrics(pred_seeds, label, extra):
    rows = []
    for hz, c in [("1 h", [0]), ("24 h", [23]), ("1-24 h", list(range(24)))]:
        for hours in ["all", "daytime"]:
            msk = np.ones_like(DAY[:, c]) if hours == "all" else DAY[:, c]; y = Y[:, c][msk]
            r = [np.sqrt(((p[:, c][msk] - y)**2).mean()) for p in pred_seeds]; a = [np.abs(p[:, c][msk] - y).mean() for p in pred_seeds]
            rc = np.sqrt(((CLIM[:, c][msk] - y)**2).mean())
            rows.append(dict(model=label, **extra, horizon=hz, hours=hours, n_seeds=len(pred_seeds), RMSE_kg=np.mean(r), RMSE_sd=np.std(r), MAE_kg=np.mean(a), skill_vs_climatology=1 - np.mean(r)/rc))
    return rows

def cat(dct):  # dct: month -> array; concatenated in test month order
    return np.concatenate([dct[m] for m in M4])

# ---------------- 1b: ablation of state inputs, networks ----------------
abl_jobs = [(k, v, m, s, DEFAULT[k], "ablation") for v in ["no SOC", "weather+calendar only"] for k in ["LSTM", "GRU", "Transformer"] for m in M4 for s in f.SEEDS]
abl = run_jobs(abl_jobs, "ablation_nets")
rows = []
for k in ["LSTM", "GRU", "Transformer"]:
    for v in ["no SOC", "weather+calendar only"]:
        seeds = [cat({m: next(p for i, p in abl if i["kind"] == k and i["variant"] == v and i["month"] == m and i["seed"] == s) for m in M4}) for s in f.SEEDS]
        rows += metrics(seeds, k, dict(inputs=v))
    for v in ["full", "no past H2"]:
        seeds = [np.concatenate([P[f"{k}|{v}|{m}|{s}"] for m in M4]) for s in f.SEEDS]
        rows += metrics(seeds, k, dict(inputs=v))
# ridge and random forest for the two new variants (training hours = tr only, as in the fair baselines)
def lin_rf(vname, month, ridge_alpha=1.0, rf=dict(min_samples_leaf=5, max_features=0.33), score_val=False):
    tr, va, te = f.origins(d, month); Z, mu, sd = f.scale(X, tr[-1] + 1); cols = VARS[vname]
    A = f.windows(Z[:, cols], tr).reshape(len(tr), -1); Yt = np.stack([h2[t+1:t+1+H] for t in tr])
    ev = va if score_val else te; B = f.windows(Z[:, cols], ev).reshape(len(ev), -1)
    pr = Ridge(alpha=ridge_alpha).fit(A, Yt).predict(B)
    pf = RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=2, **rf).fit(A, Yt).predict(B)
    return np.clip(pr, 0, None), np.clip(pf, 0, None)
for v in ["no SOC", "weather+calendar only"]:
    r_, f_ = zip(*[lin_rf(v, m) for m in M4])
    rows += metrics([np.concatenate(r_)], "Ridge", dict(inputs=v)); rows += metrics([np.concatenate(f_)], "Random forest", dict(inputs=v))
fb = np.load(os.path.join(base, "predictions_baselines_fair.npz"))
for n in ["Ridge", "Random forest"]:
    for v in ["full", "no past H2"]: rows += metrics([fb[f"{n}|{v}"]], n, dict(inputs=v))
pd.DataFrame(rows).to_csv(os.path.join(out, "item1b_ablation_metrics.csv"), index=False)
print("ablation done", flush=True)

# ---------------- 4: equal-budget tuning ----------------
tune_jobs = [(k, "full", m, 0, hp, "tune") for k in GRID for hp in GRID[k] for m in M4]
tune = run_jobs(tune_jobs, "tuning_nets_seed0")
sel = {}; vrows = []
for k in GRID:
    for m in M4:
        cand = [(i["val_mse"], i["hp"]) for i, p in tune if i["kind"] == k and i["month"] == m]
        for hp_ in GRID[k]:
            v = next(i["val_mse"] for i, p in tune if i["kind"] == k and i["month"] == m and i["hp"] == hp_); vrows.append(dict(model=k, month=m, config=str(hp_), val_mse_scaled=v))
        sel[(k, m)] = min(cand, key=lambda t: t[0])[1]
final_jobs = [(k, "full", m, s, sel[(k, m)], "final") for k in GRID for m in M4 for s in (1, 2, 3, 4)]
fin = run_jobs(final_jobs, "tuning_nets_final")
trows = []
for k in GRID:
    seeds = []
    for s in f.SEEDS:
        pd_ = {}
        for m in M4:
            src = tune if s == 0 else fin
            pd_[m] = next(p for i, p in src if i["kind"] == k and i["month"] == m and i["seed"] == s and i["hp"] == sel[(k, m)])
        seeds.append(cat(pd_))
    trows += metrics(seeds, k, dict(inputs="full (tuned)"))
    for m in M4: vrows.append(dict(model=k, month=m, config="SELECTED " + str(sel[(k, m)]), val_mse_scaled=np.nan))
np.savez_compressed(os.path.join(out, "tuned_net_predictions.npz"), **{f"{k}|{s}": cat({m: next(p for i, p in (tune if s == 0 else fin) if i["kind"] == k and i["month"] == m and i["seed"] == s and i["hp"] == sel[(k, m)]) for m in M4}) for k in GRID for s in f.SEEDS})

# ridge / RF / SARIMA tuned on the validation block only
RIDGE = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
RF = [dict(min_samples_leaf=l, max_features=mf) for l in (3, 5, 10) for mf in (0.33, 0.66)]
ORD = [(1, 0, 1), (2, 0, 1), (2, 0, 2), (3, 0, 1)]
def val_mse_lin(month, kind, cfg):
    tr, va, te = f.origins(d, month); Z, mu, sd = f.scale(X, tr[-1] + 1); cols = VARS["full"]
    A = f.windows(Z[:, cols], tr).reshape(len(tr), -1); Yt = np.stack([h2[t+1:t+1+H] for t in tr])
    B = f.windows(Z[:, cols], va).reshape(len(va), -1); Yv = np.stack([h2[t+1:t+1+H] for t in va])
    m = Ridge(alpha=cfg) if kind == "Ridge" else RandomForestRegressor(n_estimators=60, random_state=0, n_jobs=2, **cfg)
    return float(((np.clip(m.fit(A, Yt).predict(B), 0, None) - Yv)**2).mean())
def sarima_preds(month, order, which):
    tr, va, te = f.origins(d, month); s = h2.astype(float); orig = te if which == "test" else va
    res = SARIMAX(s[:tr[-1]+H+1], order=order, seasonal_order=(1, 1, 1, 24)).fit(disp=False, maxiter=60); full = res.apply(s)
    Zm, Tm = full.model.ssm["design"], full.model.ssm["transition"]; a = full.predicted_state[:, orig+1]
    pred, Mx = np.zeros((len(orig), H)), np.eye(Tm.shape[0])
    for k in range(H): pred[:, k] = (Zm @ Mx @ a)[0]; Mx = Tm @ Mx
    return np.clip(pred, 0, None)
ckb = os.path.join(out, "ckpt_baselines_tuning.pkl")
if os.path.exists(ckb): bt = pickle.load(open(ckb, "rb"))
else:
    bt = dict(); t0 = time.time()
    for m in M4:
        for kind, grid in [("Ridge", RIDGE), ("Random forest", RF)]:
            sc = [val_mse_lin(m, kind, g) for g in grid]; bt[(kind, m)] = (grid, sc)
            vrows += [dict(model=kind, month=m, config=str(g), val_mse_scaled=s_) for g, s_ in zip(grid, sc)]
        sc = []
        for o in ORD:
            p = sarima_preds(m, o, "val"); tr, va, te = f.origins(d, m); Yv = np.stack([h2[t+1:t+1+H] for t in va]); sc.append(float(((p - Yv)**2).mean()))
        bt[("SARIMA", m)] = (ORD, sc); vrows += [dict(model="SARIMA", month=m, config=str(o), val_mse_scaled=s_) for o, s_ in zip(ORD, sc)]
        print("baseline tuning month", m, f"{time.time()-t0:.0f}s", flush=True)
    pickle.dump(bt, open(ckb, "wb"))
btp = {}
for kind in ["Ridge", "Random forest", "SARIMA"]:
    per = {}
    for m in M4:
        grid, sc = bt[(kind, m)]; g = grid[int(np.argmin(sc))]; vrows.append(dict(model=kind, month=m, config="SELECTED " + str(g), val_mse_scaled=np.nan))
        if kind == "SARIMA": per[m] = sarima_preds(m, g, "test")
        elif kind == "Ridge": per[m] = lin_rf("full", m, ridge_alpha=g)[0]
        else: per[m] = lin_rf("full", m, rf=g)[1]
    btp[kind] = cat(per); trows += metrics([btp[kind]], kind, dict(inputs="full (tuned)"))
np.savez_compressed(os.path.join(out, "tuned_baseline_predictions.npz"), **btp)
pd.DataFrame(trows).to_csv(os.path.join(out, "item4_tuned_metrics.csv"), index=False)
pd.DataFrame(vrows).to_csv(os.path.join(out, "item4_tuning_validation_scores.csv"), index=False)
t = pd.DataFrame(trows); print(t[t.hours == "all"].pivot_table(index="model", columns="horizon", values="RMSE_kg").round(3).to_string())
print("ALL DONE", flush=True)
