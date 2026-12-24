"""Step 12: retrain every step 10 model with the same settings and seeds, and save it.
Usage: python forecast_step12_save_models.py <step10 folder> <output folder>
Baselines use the fair training hours (same as the networks)."""
import sys, os, json, numpy as np, torch, joblib
from concurrent.futures import ProcessPoolExecutor
base, out = sys.argv[1], sys.argv[2]; md = os.path.join(out, "models"); os.makedirs(md, exist_ok=True)
sys.path.insert(0, base); import forecast_step10 as f
src = open(os.path.join(base, "forecast_step10.py")).read()
def patch(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)
def tag(*a): return "_".join(str(x).replace(" ", "-") for x in a)
f.MD, f.tag, f.joblib = md, tag, joblib
body = src[src.index("def train_one("):src.index("def baselines(")]
body = patch(body, "    model.load_state_dict(state); model.eval()\n",
             "    model.load_state_dict(state); model.eval()\n    torch.save(state, os.path.join(MD, tag(kind, inputs, f'm{month:02d}', f's{seed}') + '.pt'))\n")
body += src[src.index("def baselines("):src.index("def dm_test(")]
body = patch(body, "trva = np.arange(tr[0], va[-1]+1)", "trva = tr")
body = patch(body, "s[:va[-1]+H+1]", "s[:tr[-1]+H+1]")
body = patch(body, '.fit(A, Y).predict(B)\n        rf =', ".fit(A, Y).predict(B)\n        joblib.dump(Ridge(alpha=1.0).fit(A, Y), os.path.join(MD, tag('Ridge', inputs, f'm{month:02d}') + '.joblib'), compress=3)\n        rf =")
body = patch(body, 'out[("Random forest", inputs)] = rf.fit(A, Y).predict(B)', "out[('Random forest', inputs)] = rf.fit(A, Y).predict(B)\n        joblib.dump(rf, os.path.join(MD, tag('RandomForest', inputs, f'm{month:02d}') + '.joblib'), compress=3)")
body = patch(body, "    full = res.apply(s)\n", "    json.dump(dict(order=[2,0,1], seasonal_order=[1,1,1,24], params=res.params.tolist()), open(os.path.join(MD, f'SARIMA_m{month:02d}.json'), 'w'))\n    full = res.apply(s)\n")
f.json = json
exec(body, f.__dict__)
path = os.path.join(base, "input_B100.csv")
if __name__ == "__main__":
    d, h2, X = f.load(path)
    sc = {}
    for m in f.TEST_MONTHS:
        tr = f.origins(d, m)[0]; _, mu, sd = f.scale(X, tr[-1]+1)
        sc[str(m)] = dict(mean=mu.tolist(), std=sd.tolist())
        f.baselines(path, m); print("baselines saved, month", m, flush=True)
    json.dump(dict(columns=["h2_kg", "GHI_Wm2", "SOC_pct", "hour_sin", "hour_cos", "doy_sin", "doy_cos"], by_test_month=sc),
              open(os.path.join(md, "scalers.json"), "w"), indent=1)
    jobs = [(k, i, m, s, path) for i in ["full", "no past H2"] for k in ["LSTM", "GRU", "Transformer"] for m in f.TEST_MONTHS for s in f.SEEDS]
    with ProcessPoolExecutor(max_workers=2) as ex:
        for n, _ in enumerate(ex.map(f.train_one, jobs), 1):
            if n % 20 == 0: print(n, "of", len(jobs), flush=True)
