"""Rebuilds the results from the hourly simulation files.

    python run_all.py           tables and metrics from the saved forecasts (a few minutes)
    python run_all.py --train   also retrains every forecasting model (about 2 hours on two CPU cores)
"""
import os, sys, subprocess, time
R = os.path.dirname(os.path.abspath(__file__))
p = lambda *a: os.path.join(R, *a)
H25, H24, EL, F, ML, AN, TB, MD = p("data", "hourly_2025"), p("data", "hourly_2024"), p("electrolyzer"), p("forecasting"), p("ml"), p("analysis"), p("tables"), p("saved_models")
train = "--train" in sys.argv

def run(script, *args):
    t = time.time()
    subprocess.run([sys.executable, "-u", script, *args], cwd=os.path.dirname(script), check=True)
    print(f"== {os.path.basename(script)} done in {time.time()-t:.0f} s", flush=True)

run(p("forecasting", "make_input.py"), H25, EL, p("forecasting", "input_B100.csv"))
if train:
    run(p("forecasting", "forecast_step10.py"), p("forecasting", "input_B100.csv"), F)
run(p("forecasting", "forecast_step10_fair.py"), F)
run(p("forecasting", "compute_fair_daytime.py"), F)
run(p("analysis", "item1_metrics.py"), F, AN)
if train:
    run(p("forecasting", "forecast_step11.py"), F, ML)
    run(p("forecasting", "forecast_step11b_figs.py"), ML)
    run(p("analysis", "item1b_4_ablation_tuning.py"), F, AN)
    os.makedirs(MD, exist_ok=True)
    run(p("forecasting", "forecast_step12_save_models.py"), F, MD)
    run(p("analysis", "item5b_out_of_year_2024.py"), F, os.path.join(MD, "models"), H24, p("analysis", "out_of_year_2024"))
run(p("analysis", "item5c_availability_table.py"), H25, H25, H24, H24, EL, p("tables", "item5c_availability_table.csv"))
run(p("analysis", "item2_aux_degradation.py"), H25, EL, AN)
run(p("analysis", "item2b_aux_resistance_from_matlab.py"), H25, H25, EL, AN)
run(p("tables", "make_tables.py"), H25, EL, TB)
run(p("tables", "make_extra_tables.py"), H25, EL, TB)
run(p("tables", "make_sensitivity.py"), H25, EL, TB)
print("ALL DONE")
