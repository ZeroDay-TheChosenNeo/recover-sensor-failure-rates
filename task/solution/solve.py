"""Reference: Horvitz-Thompson age-specific hazards, standardised survival."""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

DATA = os.environ.get("SENSOR_DATA", "/app/data")
OUT = os.environ.get("SENSOR_OUT", "/app/failure_rates.json")
MAX_AGE = 60


def estimate(log, models, target):
    """Fit the marginal discrete hazard to the probability-weighted risk set.

    A smooth age curve pools finite-sample empty cells without borrowing model or
    environment effects. The inclusion weights, not the regression form, remove
    the archive's inspection selection.
    """
    mcat = pd.Categorical(log["sensor_model"], categories=models)
    envs = list(target)
    ecat = pd.Categorical(log["environment"], categories=envs)
    age = log["age_month"].to_numpy(float) / (MAX_AGE - 1)
    columns = [np.ones(len(log))]
    columns += [(mcat.codes == j).astype(float) for j in range(1, len(models))]
    columns += [(ecat.codes == j).astype(float) for j in range(1, len(envs))]
    columns += [age, age ** 2, age ** 3]
    x = np.column_stack(columns)
    y = log["failed_next_month"].to_numpy(float)
    w = 1.0 / log["inspection_probability"].to_numpy(float)

    def objective(beta):
        eta = x @ beta
        p = 1.0 / (1.0 + np.exp(-eta))
        loss = np.sum(w * (np.logaddexp(0.0, eta) - y * eta))
        grad = x.T @ (w * (p - y))
        return float(loss), grad

    start = np.zeros(x.shape[1])
    start[0] = -5.0
    fit = minimize(objective, start, jac=True, method="L-BFGS-B",
                   options={"maxiter": 500, "ftol": 1e-12})
    if not fit.success:
        raise RuntimeError(f"hazard fit failed: {fit.message}")

    out = {}
    for mi, model in enumerate(models):
        cumulative = 0.0
        for ei, (env, target_weight) in enumerate(target.items()):
            a = np.arange(MAX_AGE, dtype=float) / (MAX_AGE - 1)
            pred = [np.ones(MAX_AGE)]
            pred += [np.full(MAX_AGE, mi == j, float) for j in range(1, len(models))]
            pred += [np.full(MAX_AGE, ei == j, float) for j in range(1, len(envs))]
            pred += [a, a ** 2, a ** 3]
            eta = np.column_stack(pred) @ fit.x
            h = 1.0 / (1.0 + np.exp(-eta))
            cumulative += target_weight * (1.0 - np.prod(1.0 - h))
        out[model] = float(cumulative)
    return out


def main():
    log = pd.read_csv(f"{DATA}/inspections.csv.gz")
    models = pd.read_csv(f"{DATA}/sensor_models.csv")["sensor_model"].tolist()
    target_frame = pd.read_csv(f"{DATA}/standard_fleet.csv")
    target = dict(zip(target_frame["environment"], target_frame["target_weight"]))
    values = estimate(log, models, target)
    report = {
        "failure_rate_by_60_months": values,
        "ranking_lowest_failure_first": sorted(values, key=values.get),
    }
    with open(OUT, "w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2), file=sys.stderr)


if __name__ == "__main__":
    main()
