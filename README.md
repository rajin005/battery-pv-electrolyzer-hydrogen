# Battery-Buffered Photovoltaic-Electrolyzer DC Microgrid for Green Hydrogen Production with Day-Ahead Hydrogen Forecasting

Data and code for a simulation study of an islanded photovoltaic (PV), battery and proton exchange membrane (PEM) electrolyzer DC microgrid, driven by hourly weather for Dhaka, Bangladesh (2024 and 2025). All results are simulated. No hardware measurements are included.

## Contents

| Folder | What is inside |
|---|---|
| `matlab/GH_rebuild/` | MATLAB scripts that build the modified Simulink models and run the cases, with the two weather files |
| `data/hourly_2025/`, `data/hourly_2024/` | Hourly simulation output for every case |
| `data/voltage_weeks/` | One-minute DC bus voltage and power traces for selected weeks |
| `electrolyzer/` | PEM stack model used for all hydrogen values, and the digitised polarisation curve |
| `forecasting/` | Forecasting code, fixed seeds, saved predictions and metrics |
| `analysis/` | Ablation, tuning, statistical tests, 2024 test, auxiliary load and degradation checks |
| `ml/` | Permutation importance, correlations and error by forecast horizon |
| `tables/` | Result tables and the scripts that make them |

## Rebuild the results (Python 3.13)

```
pip install -r requirements.txt
python run_all.py            # tables and metrics from the saved forecasts (a few minutes)
python run_all.py --train    # also retrains every model (about 2 hours on two CPU cores)
```

Retraining on another machine or library version can change the neural network results slightly.

## Rebuild the simulation data (MATLAB R2025b)

The models are built from the MathWorks example **Green Hydrogen Microgrid**. MathWorks files are not redistributed here. Open the example in your own MATLAB installation (with the products it requires), copy its model and `.m` files into `matlab/GH_rebuild/`, make that the current folder, and run the scripts in this order.

| Order | Script | What it does |
|---|---|---|
| 1 | `rebuild_step4c_run.m` | Builds `GH_v2` (new battery controller and converter) |
| 2 | `rebuild_step5_weather.m` | Builds `GH_v3` (weather input, electrolyzer power band) |
| 3 | `rebuild_step6_socfb.m` | Builds `GH_v4` (state-of-charge feedback) |
| 4 | `rebuild_step7_calib.m` | Calibrates the feedback gain |
| 5 | `rebuild_step8_year.m` | Full-year 2025 runs, including PV only and 60 kW |
| 6 | `rebuild_step12_year2024.m` | Full-year 2024 runs, including PV only |
| 7 | `rebuild_step14_extra_runs.m` | Extra sizing cases, including 60 kW with 10500 Ah |
| 8 | `rebuild_step15_cutoff_test.m` | Builds `GH_v5` (low-charge cut-off) and tests it on short weeks |
| 9 | `rebuild_step16_cutoff_reruns.m` | Full-year reruns with `GH_v5` |
| 10 | `rebuild_step17_pvonly_voltage.m` | PV-only bus voltage weeks |

Where a later script reruns a case, the later result is the one in `data/`.

## Data files

| File name | Case |
|---|---|
| `PVonly` | No battery |
| `B060`, `B080`, `B100`, `B140` | Stack rating in kW, 7000 Ah battery |
| `B100_1750Ah`, `B100_3500Ah`, `B100_5250Ah`, `B10500` | 100 kW stack, other battery capacities |
| `G060_3500`, `G060_10500`, `G140_3500`, `G140_10500` | Stack rating (kW) and battery capacity (Ah) |
| `AUX2`, `AUX5` | 100 kW with 2 % or 5 % auxiliary load |
| `P060_AUX2` and similar | Other ratings with auxiliary load |
| `R003`, `R00075` | Battery internal resistance of 0.003 or 0.00075 ohm |

Columns of the hourly files: `month`, `day`, `hour`, `GHI_Wm2`, `PSolar_kW` (PV array; small negative values at night are dark current), `PElec_kW` (electrolyzer), `PStorage_kW` (positive when charging), `SOC_pct`, `H2_month_kg`.

`H2_month_kg` in `data/` is the running monthly estimate of the Simulink example's own electrolyzer block. It is **not** the value reported in the paper. Reported hydrogen values come from `electrolyzer/pem_model.py`; `forecasting/input_B100.csv` already uses them.

## Sources

- Weather: NASA Prediction Of Worldwide Energy Resources (POWER), https://power.larc.nasa.gov/
- Stack voltage model and measured curve: Liso et al. (2018), Energies, https://doi.org/10.3390/en11123273

Note on the auxiliary-load files: the auxiliary-load values in the paper come from full plant re-runs (data files with AUX in the name), in which the controller supplies the load. The files analysis/item2_aux_fixed_sweep.csv, item2_aux_breakeven.csv and item2_aux_proportional.csv are an earlier rough check that subtracts the load from a finished run without re-running the controller. This pushes the battery-fed stack below its minimum load, so their large losses are artefacts. They are not used in the paper.
