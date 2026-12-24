"""Item 2: auxiliary load break-even, degradation sensitivity and cycling descriptors (battery vs PV-only).
Usage: python item2_aux_degradation.py <step8 hourly folder> <step13_pem folder> <out folder>
Every number is a parametric sweep of the existing hourly simulation output; no parameter value here is claimed to be the real one."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[2]); import pem_model as pem
hd, out = sys.argv[1], sys.argv[3]
files = {60: "B060", 80: "B080", 100: "B100", 140: "B140"}
THR = 0.195
pv = pd.read_csv(f"{hd}/PVonly.csv")

def year_kg(P, R, aux_fixed=0.0, aux_prop=0.0, delta=0.0):
    """aux_fixed: fraction of rating drawn while the stack runs. aux_prop: extra fraction of stack power. delta: voltage rise at year end (linear in time)."""
    P = np.asarray(P, float); n = len(P)
    avail = P - aux_fixed*R
    stack = np.minimum(avail/(1+aux_prop), R)
    on = (avail > 0) & (stack >= THR*R)
    u = np.where(on, stack, 0.0)
    f = 1 + delta*np.arange(n)/n
    kg = np.where(on, pem.kg_from_power(u/f, R, 1.5, 353.15), 0.0)
    return kg.sum(), u, on

rows = []
for R, key in files.items():
    bat = pd.read_csv(f"{hd}/{key}.csv")
    for a in np.round(np.arange(0, 0.2001, 0.0025), 4):
        kp, _, _ = year_kg(pv.PElec_kW.values, R, aux_fixed=a); kb, _, _ = year_kg(bat.PElec_kW.values, R, aux_fixed=a)
        rows.append(dict(rating_kW=R, aux_fixed_frac=a, H2_PVonly_kg=kp, H2_battery_kg=kb, gain_pct=100*(kb-kp)/kp if kp > 0 else np.nan))
sweep = pd.DataFrame(rows); sweep.to_csv(f"{out}/item2_aux_fixed_sweep.csv", index=False)

be = []
for R, g in sweep.groupby("rating_kW"):
    g = g.sort_values("aux_fixed_frac"); d = (g.H2_battery_kg - g.H2_PVonly_kg).values; x = g.aux_fixed_frac.values
    idx = np.where(np.sign(d[:-1])*np.sign(d[1:]) < 0)[0]
    star = np.nan
    if len(idx): i = idx[0]; star = x[i] + (0-d[i])*(x[i+1]-x[i])/(d[i+1]-d[i])
    at = lambda a, c: float(g.loc[np.isclose(g.aux_fixed_frac, a), c].iloc[0])
    be.append(dict(rating_kW=R, gain_pct_aux0=at(0.0, "gain_pct"), gain_pct_aux2=at(0.02, "gain_pct"), gain_pct_aux5=at(0.05, "gain_pct"),
                   gain_pct_aux10=at(0.10, "gain_pct"), breakeven_aux_frac=star, swept_up_to=x.max()))
be = pd.DataFrame(be); be.to_csv(f"{out}/item2_aux_breakeven.csv", index=False)

prop = []
for R, key in files.items():
    bat = pd.read_csv(f"{hd}/{key}.csv")
    for b in [0.0, 0.05, 0.10, 0.20]:
        kp, _, _ = year_kg(pv.PElec_kW.values, R, aux_prop=b); kb, _, _ = year_kg(bat.PElec_kW.values, R, aux_prop=b)
        prop.append(dict(rating_kW=R, aux_prop_frac=b, H2_PVonly_kg=kp, H2_battery_kg=kb, gain_pct=100*(kb-kp)/kp))
pd.DataFrame(prop).to_csv(f"{out}/item2_aux_proportional.csv", index=False)

deg = []
for R, key in files.items():
    bat = pd.read_csv(f"{hd}/{key}.csv")
    for dl in [0.0, 0.02, 0.05, 0.10]:
        kp, _, _ = year_kg(pv.PElec_kW.values, R, delta=dl); kb, _, _ = year_kg(bat.PElec_kW.values, R, delta=dl)
        deg.append(dict(rating_kW=R, voltage_rise_end_of_year=dl, H2_PVonly_kg=kp, H2_battery_kg=kb, gain_pct=100*(kb-kp)/kp))
deg = pd.DataFrame(deg); deg.to_csv(f"{out}/item2_degradation_sweep.csv", index=False)

cyc = []
for R, key in files.items():
    bat = pd.read_csv(f"{hd}/{key}.csv")
    for case, d in [("PV only", pv), ("PV + battery", bat)]:
        _, u, on = year_kg(d.PElec_kW.values, R)
        prev = np.r_[False, on[:-1]]; starts = int((on & ~prev).sum()); stops = int((~on & prev).sum())
        du = np.abs(np.diff(u))/R
        cyc.append(dict(rating_kW=R, case=case, hours_on=int(on.sum()), starts=starts, stops=stops,
                        mean_abs_hourly_load_change_pct_of_rating=100*du.mean(), hours_with_change_over_25pct=int((du > 0.25).sum()),
                        hours_at_rating=int((u >= 0.999*R).sum()), hours_below_30pct_load=int(((u > 0) & (u < 0.30*R)).sum())))
pd.DataFrame(cyc).to_csv(f"{out}/item2_cycling.csv", index=False)
pd.set_option("display.width", 200)
print(be.round(4).to_string(index=False)); print(pd.DataFrame(prop).round(2).to_string(index=False))
print(deg.round(2).to_string(index=False)); print(pd.DataFrame(cyc).round(2).to_string(index=False))
