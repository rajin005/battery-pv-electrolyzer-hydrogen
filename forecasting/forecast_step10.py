"""Step 10: hourly hydrogen forecasting on the full-year base case (7000 Ah, 100 kW).
Usage: python forecast_step10.py <B100.csv from step 8> <output folder>
Target: hydrogen made in each hour (kg), for the next 24 hours.
Folds: test May, Jul, Sep, Nov; train = everything earlier; validation = last 14 days before the test month.
No future weather is used. Inputs: past 48 h."""
import sys, os, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from concurrent.futures import ProcessPoolExecutor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX

L, H, SEEDS, TEST_MONTHS = 48, 24, [0, 1, 2, 3, 4], [5, 7, 9, 11]

def load(path):
    d = pd.read_csv(path)
    assert len(d) == 8760
    h2 = d.groupby("month").H2_month_kg.diff().fillna(d.H2_month_kg).values
    doy = np.repeat(np.arange(365), 24)
    X = np.column_stack([h2, d.GHI_Wm2, d.SOC_pct,
                         np.sin(2*np.pi*d.hour/24), np.cos(2*np.pi*d.hour/24),
                         np.sin(2*np.pi*doy/365), np.cos(2*np.pi*doy/365)]).astype(np.float32)
    return d, h2.astype(np.float32), X

def origins(d, month):
    """origin t = last known hour; targets are t+1 .. t+24"""
    m = d.month.values
    first, last = np.where(m == month)[0][[0, -1]]
    val0 = first - 14*24
    tr = np.arange(L-1, val0-H)                 # targets end before validation
    va = np.arange(val0-1, first-H)             # targets end before test
    te = np.arange(first-1, last-H+1)           # targets inside the test month
    return tr, va, te

def windows(X, idx):
    return np.stack([X[t-L+1:t+1] for t in idx])

def scale(X, tr_end):
    mu, sd = X[:tr_end].mean(0), X[:tr_end].std(0) + 1e-8
    mu[3:], sd[3:] = 0, 1                       # calendar terms left as they are
    return (X - mu)/sd, mu, sd

class Rec(nn.Module):
    def __init__(s, kind, nin, hid):
        super().__init__()
        s.r = (nn.LSTM if kind == "LSTM" else nn.GRU)(nin, hid, batch_first=True)
        s.head = nn.Linear(hid, H)
    def forward(s, x):
        return s.head(s.r(x)[0][:, -1])

class Trans(nn.Module):
    def __init__(s, nin, d=32):
        super().__init__()
        s.inp = nn.Linear(nin, d)
        pos = np.arange(L)[:, None]; div = np.exp(np.arange(0, d, 2)*(-np.log(10000.0)/d))
        pe = np.zeros((L, d), np.float32); pe[:, 0::2] = np.sin(pos*div); pe[:, 1::2] = np.cos(pos*div)
        s.register_buffer("pe", torch.from_numpy(pe))
        s.enc = nn.TransformerEncoderLayer(d, nhead=2, dim_feedforward=48, dropout=0.1, batch_first=True)
        s.head = nn.Linear(d, H)
    def forward(s, x):
        return s.head(s.enc(s.inp(x) + s.pe)[:, -1])

def make(kind, nin):
    return Trans(nin) if kind == "Transformer" else Rec(kind, nin, 40 if kind == "LSTM" else 47)

def train_one(job):
    kind, inputs, month, seed, path = job
    torch.set_num_threads(1); torch.manual_seed(seed); np.random.seed(seed)
    d, h2, X = load(path)
    tr, va, te = origins(d, month)
    Z, mu, sd = scale(X, tr[-1]+1)
    y = (h2 - mu[0])/sd[0]
    cols = list(range(7)) if inputs == "full" else list(range(1, 7))   # ablation drops past H2
    W = lambda idx: torch.from_numpy(windows(Z[:, cols], idx))
    T = lambda idx: torch.from_numpy(np.stack([y[t+1:t+1+H] for t in idx]))
    Xtr, Ytr, Xva, Yva = W(tr), T(tr), W(va), T(va)
    model = make(kind, len(cols)); opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    best, state, wait, t0 = 1e9, None, 0, time.time()
    for epoch in range(60):
        model.train(); perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 128):
            b = perm[i:i+128]; opt.zero_grad()
            loss = ((model(Xtr[b]) - Ytr[b])**2).mean(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad(): v = ((model(Xva) - Yva)**2).mean().item()
        if v < best - 1e-5: best, state, wait = v, {k: p.clone() for k, p in model.state_dict().items()}, 0
        else: wait += 1
        if wait >= 8: break
    model.load_state_dict(state); model.eval()
    with torch.no_grad(): pred = model(W(te)).numpy()*sd[0] + mu[0]
    info = dict(model=kind, inputs=inputs, month=month, seed=seed, epochs=epoch+1, val_mse=best,
                params=sum(p.numel() for p in model.parameters()), seconds=round(time.time()-t0, 1))
    return info, np.clip(pred, 0, None)

def baselines(path, month):
    d, h2, X = load(path)
    tr, va, te = origins(d, month)
    trva = np.arange(tr[0], va[-1]+1)
    Y = np.stack([h2[t+1:t+1+H] for t in trva])
    out = {("Persistence", "full"): np.repeat(h2[te][:, None], H, 1),
           ("Same hour yesterday", "full"): np.stack([h2[t+1-24:t+1] for t in te])}
    Z, mu, sd = scale(X, tr[-1]+1)
    for inputs, cols in [("full", list(range(7))), ("no past H2", list(range(1, 7)))]:
        A = windows(Z[:, cols], trva).reshape(len(trva), -1); B = windows(Z[:, cols], te).reshape(len(te), -1)
        out[("Ridge", inputs)] = Ridge(alpha=1.0).fit(A, Y).predict(B)
        rf = RandomForestRegressor(n_estimators=60, min_samples_leaf=5, max_features=0.33, random_state=0, n_jobs=2)
        out[("Random forest", inputs)] = rf.fit(A, Y).predict(B)
    s = h2.astype(float)
    res = SARIMAX(s[:va[-1]+H+1], order=(2, 0, 1), seasonal_order=(1, 1, 1, 24)).fit(disp=False, maxiter=60)
    full = res.apply(s)
    Zm, Tm = full.model.ssm["design"], full.model.ssm["transition"]
    a = full.predicted_state[:, te+1]
    pred, M = np.zeros((len(te), H)), np.eye(Tm.shape[0])
    for k in range(H):
        pred[:, k] = (Zm @ M @ a)[0]; M = Tm @ M
    out[("SARIMA", "full")] = pred
    return {k: np.clip(v, 0, None) for k, v in out.items()}

def dm_test(e1, e2, lag):
    """Diebold-Mariano on squared errors, Newey-West variance. Negative statistic: first is better."""
    from scipy.stats import norm
    x = e1 - e2; n = len(x); c = x - x.mean()
    v = c @ c/n + 2*sum((1-k/(lag+1))*(c[k:] @ c[:-k])/n for k in range(1, lag+1))
    stat = x.mean()/np.sqrt(v/n)
    return stat, 2*norm.sf(abs(stat))

if __name__ == "__main__":
    path, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
    d, h2, X = load(path); t0 = time.time()
    truth = {m: np.stack([h2[t+1:t+1+H] for t in origins(d, m)[2]]) for m in TEST_MONTHS}
    day = {m: np.stack([d.GHI_Wm2.values[t+1:t+1+H] > 20 for t in origins(d, m)[2]]) for m in TEST_MONTHS}
    preds, log = {}, []
    for m in TEST_MONTHS:
        for k, v in baselines(path, m).items(): preds[(k[0], k[1], m, 0)] = v
        print("baselines done, month", m, round(time.time()-t0), "s", flush=True)
    jobs = [(k, i, m, s, path) for i in ["full", "no past H2"] for k in ["LSTM", "GRU", "Transformer"]
            for m in TEST_MONTHS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for n, (info, p) in enumerate(ex.map(train_one, jobs), 1):
            preds[(info["model"], info["inputs"], info["month"], info["seed"])] = p; log.append(info)
            if n % 10 == 0: print(f"{n}/{len(jobs)} networks, {time.time()-t0:.0f} s", flush=True)
    pd.DataFrame(log).to_csv(os.path.join(out, "training_log.csv"), index=False)
    np.savez_compressed(os.path.join(out, "predictions.npz"),
                        **{"|".join(map(str, k)): v.astype(np.float32) for k, v in preds.items()},
                        **{f"truth|{m}": truth[m] for m in TEST_MONTHS})
    Yall = np.concatenate([truth[m] for m in TEST_MONTHS]); Dall = np.concatenate([day[m] for m in TEST_MONTHS])
    rows, sq = [], {}
    for name, inputs in sorted({(k[0], k[1]) for k in preds}):
        seeds = sorted({k[3] for k in preds if k[0] == name and k[1] == inputs})
        P = [np.concatenate([preds[(name, inputs, m, s)] for m in TEST_MONTHS]) for s in seeds]
        sq[(name, inputs)] = np.mean([(p - Yall)**2 for p in P], axis=0)
        for hz, c in [("1 h", [0]), ("24 h", [23]), ("1-24 h", list(range(24)))]:
            for hours in ["all", "daytime"]:
                mask = np.ones_like(Dall[:, c]) if hours == "all" else Dall[:, c]
                vals = []
                for p in P:
                    y, e = Yall[:, c][mask], p[:, c][mask] - Yall[:, c][mask]
                    vals.append((np.sqrt(np.mean(e**2)), np.mean(np.abs(e)), 1 - np.sum(e**2)/np.sum((y-y.mean())**2)))
                v = np.array(vals)
                rows.append(dict(model=name, inputs=inputs, horizon=hz, hours=hours, seeds=len(seeds),
                                 RMSE_kg=v[:, 0].mean(), RMSE_sd=v[:, 0].std(ddof=1) if len(seeds) > 1 else 0.0,
                                 MAE_kg=v[:, 1].mean(), R2=v[:, 2].mean()))
    pd.DataFrame(rows).to_csv(os.path.join(out, "metrics.csv"), index=False)
    dm = []
    for nn_name in ["LSTM", "GRU", "Transformer"]:
        for base in ["Persistence", "Same hour yesterday", "Ridge", "Random forest", "SARIMA"]:
            for h in [1, 24]:
                st, p = dm_test(sq[(nn_name, "full")][:, h-1], sq[(base, "full")][:, h-1], lag=max(h-1, 24))
                dm.append(dict(model=nn_name, against=base, horizon_h=h, DM_stat=st, p_value=p))
    pd.DataFrame(dm).to_csv(os.path.join(out, "dm_tests.csv"), index=False)
    json.dump(dict(lookback_h=L, horizon_h=H, seeds=SEEDS, test_months=TEST_MONTHS, torch=torch.__version__,
                   total_seconds=round(time.time()-t0)), open(os.path.join(out, "settings.json"), "w"), indent=1)
    print("DONE", round(time.time()-t0), "s")
