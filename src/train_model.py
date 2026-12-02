"""
Surrogate models + NSGA-II for Chlorella vulgaris cultivation in aquaculture wastewater.

Changes from v1.0 (see README, "Changes in v1.1"):
  * One model per output, each trained on every row where that output is reported
    (v1.0 dropped any row with a missing output and trained on 4 rows).
  * Leave-one-out cross-validation for every output, compared with a
    "predict the training mean" baseline (v1.0 scored R^2 on a single test row).
  * Influent characteristics (TN0, TP0, COD0) are fixed to a scenario instead of
    being optimised: an operator cannot choose the wastewater that arrives.
  * The search is limited to the range of conditions seen in the data
    (v1.0 searched far outside it, where a random forest cannot extrapolate).
  * Each Pareto solution carries a spread across trees as a rough uncertainty
    and its distance to the nearest observed condition.
  * COD removal is reported but not modelled: only 5 rows report it.
"""

import os
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneOut

from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize

SEED = 42

INFLUENT = ["TN₀ (mg/L)", "TP₀ (mg/L)", "COD₀"]
OPERATING = ["pH", "Light (μmol/m²/s)", "Temp (°C)", "Cultivation Time (days)"]
FEATURES = ["pH", "Light (μmol/m²/s)", "Temp (°C)", "TN₀ (mg/L)", "TP₀ (mg/L)",
            "COD₀", "Cultivation Time (days)"]

TARGETS = {
    "N_rem": "N Removal Efficiency (%)",
    "P_rem": "P Removal Efficiency (%)",
    "COD_rem": "COD rem (%)",
    "Biomass": "Biomass Yield (g/L)",
}
OPTIMISED = ["N_rem", "P_rem", "Biomass"]   # COD_rem has too few rows (see README)
MIN_ROWS_TO_MODEL = 8


def make_forest():
    return RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                 random_state=SEED)


def loocv(X, y):
    """Leave-one-out predictions for the forest and for the mean baseline."""
    pred_rf, pred_mean = np.empty(len(y)), np.empty(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = make_forest().fit(X[tr], y[tr])
        pred_rf[te] = m.predict(X[te])
        pred_mean[te] = y[tr].mean()
    return pred_rf, pred_mean


def r2(y, p):
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def train_and_validate(df, out_dir):
    models, rows = {}, []
    for short, col in TARGETS.items():
        d = df[FEATURES + [col]].dropna()
        X, y = d[FEATURES].to_numpy(float), d[col].to_numpy(float)
        row = {"output": short, "rows_available": len(d)}
        if len(d) < MIN_ROWS_TO_MODEL:
            row["note"] = f"not modelled: fewer than {MIN_ROWS_TO_MODEL} rows"
            rows.append(row)
            print(f"[SKIP] {short}: only {len(d)} rows")
            continue
        p_rf, p_mean = loocv(X, y)
        mae_rf = float(np.mean(np.abs(y - p_rf)))
        mae_mean = float(np.mean(np.abs(y - p_mean)))
        row.update({
            "loocv_mae_forest": mae_rf,
            "loocv_mae_mean_baseline": mae_mean,
            "loocv_r2_forest": r2(y, p_rf),
            "forest_better_than_baseline": mae_rf < mae_mean,
            "note": "",
        })
        rows.append(row)
        models[short] = make_forest().fit(X, y)
        print(f"[LOOCV] {short}: n={len(d)}  MAE forest={mae_rf:.3f}  "
              f"MAE mean-baseline={mae_mean:.3f}  R2={row['loocv_r2_forest']:.3f}")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "loocv_metrics.csv"), index=False)
    return models


def tree_spread(model, X):
    per_tree = np.stack([t.predict(X) for t in model.estimators_])
    return per_tree.mean(0), per_tree.std(0)


class CultivationProblem(Problem):
    """Choose operating conditions for a fixed influent; maximise the objectives."""

    def __init__(self, models, influent, lower, upper):
        super().__init__(n_var=len(OPERATING), n_obj=len(OPTIMISED),
                         xl=lower, xu=upper)
        self.models, self.influent = models, influent

    def full_inputs(self, X_op):
        full = pd.DataFrame(X_op, columns=OPERATING)
        for k, v in self.influent.items():
            full[k] = v
        return full[FEATURES].to_numpy(float)

    def _evaluate(self, X, out, *args, **kwargs):
        Xf = self.full_inputs(X)
        out["F"] = -np.column_stack([self.models[k].predict(Xf) for k in OPTIMISED])


def run_nsga2(models, df, influent, out_path):
    lower = df[OPERATING].min().to_numpy(float)
    upper = df[OPERATING].max().to_numpy(float)
    problem = CultivationProblem(models, influent, lower, upper)
    res = minimize(problem, NSGA2(pop_size=80, eliminate_duplicates=True),
                   termination=("n_gen", 150), seed=SEED, verbose=False)

    X_op = np.atleast_2d(res.X)
    Xf = problem.full_inputs(X_op)
    out = pd.DataFrame(X_op, columns=["pH", "Light", "Temp", "Time"])
    for k, v in influent.items():
        out[k.split(" ")[0]] = v
    for k in OPTIMISED:
        mean, sd = tree_spread(models[k], Xf)
        out[k] = mean
        out[k + "_tree_sd"] = sd

    # distance to the nearest observed operating condition, in standardised units
    obs = df[OPERATING].to_numpy(float)
    scale = obs.std(0, ddof=0)
    scale[scale == 0] = 1.0
    dist = np.sqrt((((X_op[:, None, :] - obs[None, :, :]) / scale) ** 2).sum(-1)).min(1)
    out["dist_to_nearest_observed"] = dist

    out = out.drop_duplicates(subset=OPTIMISED).sort_values("Biomass", ascending=False)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f"[SUCCESS] {len(out)} distinct Pareto solutions saved -> {out_path}")
    return out


if __name__ == "__main__":
    DATA = "data/chlorella_cleaned.csv"
    df = pd.read_csv(DATA)
    print(f"[INFO] {len(df)} rows loaded")

    models = train_and_validate(df, "results/validation")
    os.makedirs("results/models", exist_ok=True)
    joblib.dump(models, "results/models/forests_per_output.pkl")

    # Influent scenario: the median of the data (the most common wastewater reported)
    influent = {c: float(df[c].median()) for c in INFLUENT}
    with open("results/validation/influent_scenario.json", "w") as f:
        json.dump(influent, f, ensure_ascii=False, indent=2)
    print("[INFO] Influent scenario:", influent)

    run_nsga2(models, df, influent, "results/pareto/pareto_front.csv")
