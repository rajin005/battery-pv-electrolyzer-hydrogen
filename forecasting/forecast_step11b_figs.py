"""Redraws two step 11 figures. Usage: python forecast_step11b_figs.py <step11 folder>
Day of year is left out of the importance chart: each test fold is one month, so swapping it between test cases changes almost nothing."""
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
d = sys.argv[1]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
hz = pd.read_csv(os.path.join(d, "rmse_by_horizon.csv"), index_col=0)
st = {"Persistence": ("#999999", ":"), "SARIMA": ("#CC79A7", "-."), "Ridge": ("#E69F00", "-."), "Random forest": ("#000000", "-"),
      "LSTM": ("#56B4E9", "--"), "GRU": ("#009E73", "--"), "Transformer": ("#D55E00", "-")}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0))
for k, (c, ls) in st.items():
    ax[0].plot(hz.index, hz[k], color=c, ls=ls, label=k)
    if k != "Persistence": ax[1].plot(hz.index, hz[k], color=c, ls=ls, label=k)
ax[0].set_ylim(0, 0.9); ax[0].legend(handles=ax[0].lines[:1] if ax[0].lines[0].get_label()=="Persistence" else [l for l in ax[0].lines if l.get_label()=="Persistence"], loc="upper left"); ax[1].set_ylim(0.05, 0.27)
for a, l, title in zip(ax, "ab", ["All models", "Without persistence"]):
    a.set_xlabel("Forecast horizon (h)"); a.set_title(title, loc="left"); a.set_xticks([1, 6, 12, 18, 24])
    a.text(-0.14, 1.03, l, transform=a.transAxes, fontweight="bold")
ax[0].set_ylabel("RMSE (kg of H2 per hour)"); ax[1].legend(loc="lower right", ncol=2)
fig.tight_layout(); fig.savefig(os.path.join(d, "fig_rmse_horizon.png"), dpi=400); plt.close(fig)
it = pd.read_csv(os.path.join(d, "permutation_importance.csv"))
names = ["past H2", "sunlight (GHI)", "battery SOC", "hour of day"]
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
for a, h, l in zip(ax, [1, 24], "ab"):
    for i, (m, c, hatch) in enumerate([("Transformer", "#D55E00", ""), ("Random forest", "#0072B2", "//"), ("Ridge", "#E69F00", "..")]):
        s = it[(it.model == m) & (it.horizon_h == h)].set_index("input").rmse_increase_kg
        a.barh(np.arange(4)+(i-1)*0.27, s.loc[names].values, 0.27, color=c, hatch=hatch, label=m)
    a.set_yticks(range(4), names); a.set_title(f"{h} h ahead", loc="left"); a.set_xlabel("Rise in RMSE when shuffled (kg)")
    a.text(-0.04, 1.04, l, transform=a.transAxes, fontweight="bold")
ax[0].invert_yaxis(); ax[1].legend(loc="lower right"); fig.tight_layout(); fig.savefig(os.path.join(d, "fig_importance.png"), dpi=400)
