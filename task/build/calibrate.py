"""Run correct conventions and plausible failure modes against the real truth."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else TASK / "environment" / "data"
TRUTH = Path(sys.argv[2]) if len(sys.argv) > 2 else TASK / "tests" / "truth" / "failure_rates.npz"
MODELS = ["aster-4", "brim-7", "calder-x", "doria-pro"]
ENVS = ["indoor_dry", "indoor_dust", "outdoor_mild", "outdoor_harsh"]
MAX_AGE = 60
TOL = 0.05

log = pd.read_csv(DATA / "inspections.csv.gz")
target_frame = pd.read_csv(DATA / "standard_fleet.csv")
TARGET = dict(zip(target_frame.environment, target_frame.target_weight))
z = np.load(TRUTH)
TRUE = dict(zip([str(x) for x in z["sensor_model"]], z["failure_rate"].astype(float)))


def smooth(weight_mode="inverse", degree=3, age_mode="service", mix_mode="target"):
    mi = pd.Categorical(log.sensor_model, categories=MODELS).codes
    ei = pd.Categorical(log.environment, categories=ENVS).codes
    raw_age = (log.age_month if age_mode == "service"
               else log.age_month - log.entry_age_month).to_numpy(float)
    age = raw_age / 59.0
    cols = [np.ones(len(log))]
    cols += [(mi == j).astype(float) for j in range(1, 4)]
    cols += [(ei == j).astype(float) for j in range(1, 4)]
    cols += [age ** d for d in range(1, degree + 1)]
    x = np.column_stack(cols)
    y = log.failed_next_month.to_numpy(float)
    p = log.inspection_probability.to_numpy(float)
    if weight_mode == "inverse": w = 1.0 / p
    elif weight_mode == "unweighted": w = np.ones(len(log))
    elif weight_mode == "multiply": w = p
    elif weight_mode == "clipped": w = np.minimum(1.0 / p, 20.0)
    else: raise ValueError(weight_mode)

    def obj(b):
        eta = x @ b
        prob = 1 / (1 + np.exp(-eta))
        return (float(np.sum(w * (np.logaddexp(0, eta) - y * eta))),
                x.T @ (w * (prob - y)))
    start = np.zeros(x.shape[1]); start[0] = -5
    b = minimize(obj, start, jac=True, method="L-BFGS-B", options={"maxiter": 400}).x
    if mix_mode == "target":
        mixes = {m: np.asarray(list(TARGET.values())) for m in MODELS}
    else:
        mixes = {}
        for m in MODELS:
            c = log.loc[log.sensor_model == m, "environment"].value_counts()
            mixes[m] = np.asarray([c.get(e, 0) for e in ENVS], float) / c.sum()
    out = {}
    for m in range(4):
        total = 0
        for e in range(4):
            a = np.arange(60) / 59
            cols2 = [np.ones(60)]
            cols2 += [np.full(60, m == j, float) for j in range(1, 4)]
            cols2 += [np.full(60, e == j, float) for j in range(1, 4)]
            cols2 += [a ** d for d in range(1, degree + 1)]
            h = 1 / (1 + np.exp(-(np.column_stack(cols2) @ b)))
            total += mixes[MODELS[m]][e] * (1 - np.prod(1 - h))
        out[MODELS[m]] = float(total)
    return out


def raw_rate():
    r = log.groupby("sensor_model").failed_next_month.mean()
    return {m: float(1 - (1 - r[m]) ** 60) for m in MODELS}


def raw_model_event_share():
    # A common maintenance KPI: failing inspections / units ever inspected.
    g = log.groupby("sensor_model")
    r = g.failed_next_month.sum() / g.unit_id.nunique()
    return {m: float(min(r[m], .999999)) for m in MODELS}


ROUTES = [
    ("IPW smooth marginal hazard, cubic (reference)", lambda: smooth()),
    ("IPW smooth marginal hazard, quadratic", lambda: smooth(degree=2)),
    ("IPW smooth marginal hazard, quartic", lambda: smooth(degree=4)),
    ("IPW with weights clipped at 20", lambda: smooth(weight_mode="clipped")),
    ("unweighted smooth hazard", lambda: smooth(weight_mode="unweighted")),
    ("inclusion probability used as weight", lambda: smooth(weight_mode="multiply")),
    ("IPW but age reset at archive entry", lambda: smooth(age_mode="since_entry")),
    ("IPW but historical environment mixes", lambda: smooth(mix_mode="historical")),
    ("raw failures per inspected interval", raw_rate),
    ("failures per unit ever inspected", raw_model_event_share),
]

print("| route | " + " | ".join(MODELS) + " | max rel err | ranks correctly | verdict |")
print("| " + " | ".join(["---"] * (len(MODELS) + 4)) + " |")
true_rank = sorted(MODELS, key=TRUE.get)
for name, fn in ROUTES:
    vals = fn()
    err = max(abs(vals[m] - TRUE[m]) / TRUE[m] for m in MODELS)
    rank = sorted(MODELS, key=vals.get) == true_rank
    passed = err <= TOL and rank
    nums = " | ".join(f"{vals[m]:.5f}" for m in MODELS)
    print(f"| {name} | {nums} | {err:.2%} | {'yes' if rank else '**no**'} | {'**pass**' if passed else 'fail'} |")

print("\ntruth:", ", ".join(f"{m}={TRUE[m]:.5f}" for m in MODELS))
print("raw inspection-rate order:", " < ".join(sorted(MODELS, key=log.groupby('sensor_model').failed_next_month.mean().to_dict().get)))
