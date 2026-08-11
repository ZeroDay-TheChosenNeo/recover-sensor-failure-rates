"""Build the inspection archive and independently calculated field-failure truth.

The archive is a probability sample of at-risk unit-months, not a census. Units
enter it at different ages after surviving to entry (left truncation), and the
inspection probability depends strongly on age, model, archive epoch and a
pre-period warning index.  The inclusion probability is recorded before the
following month's failure outcome is realised.
"""
from __future__ import annotations

import gzip
import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CFG = dict(
    seed=730291,
    n_units=96_000,
    max_age=60,
    models=["aster-4", "brim-7", "calder-x", "doria-pro"],
    model_p=[0.25] * 4,
    envs=["indoor_dry", "indoor_dust", "outdoor_mild", "outdoor_harsh"],
    env_p_by_model=[
        [0.12, 0.18, 0.25, 0.45],
        [0.20, 0.25, 0.30, 0.25],
        [0.31, 0.29, 0.25, 0.15],
        [0.48, 0.28, 0.17, 0.07],
    ],
    target_env_p=[0.30, 0.25, 0.25, 0.20],
    # True hazards are deliberately ordered; observed fleet composition is not.
    model_log_hazard=[-0.43, -0.12, 0.13, 0.36],
    env_log_hazard=[-0.42, -0.08, 0.18, 0.48],
    base_logit=-6.72,
    age_linear=0.053,
    age_curve=0.00052,
    warning_effect=0.40,
    warning_sd=1.0,
    # 24% are enrolled near commissioning, preserving support at every age.
    entry_early_share=0.24,
    entry_late_means=[35, 26, 15, 6],
    entry_late_sd=7,
    admin_followup_low=18,
    admin_followup_high=61,
    epoch_names=["e2023h1", "e2023h2", "e2024h1", "e2024h2"],
    epoch_shift=[-0.24, 0.08, -0.06, 0.18],
    inspect_intercept=-2.45,
    inspect_warning=1.05,
    inspect_age_by_model=[0.075, 0.035, -0.018, -0.060],
    inspect_model_shift=[-0.10, 0.05, 0.15, 0.28],
    inspect_min=0.025,
    inspect_max=0.72,
)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def hazard(cfg, model, env, age, warning):
    a = np.asarray(age, float)
    eta = (cfg["base_logit"] + np.asarray(cfg["model_log_hazard"])[model]
           + np.asarray(cfg["env_log_hazard"])[env]
           + cfg["age_linear"] * a + cfg["age_curve"] * a * a
           + cfg["warning_effect"] * np.asarray(warning))
    return sigmoid(eta)


def inclusion_probability(cfg, model, age, warning, epoch):
    centered_age = np.asarray(age, float) - 27.0
    eta = (cfg["inspect_intercept"] + np.asarray(cfg["inspect_model_shift"])[model]
           + np.asarray(cfg["inspect_age_by_model"])[model] * centered_age
           + cfg["inspect_warning"] * np.asarray(warning)
           + np.asarray(cfg["epoch_shift"])[epoch])
    return np.clip(sigmoid(eta), cfg["inspect_min"], cfg["inspect_max"])


def true_rates(cfg):
    """Standardised failure by month 60, integrating warning with GH quadrature."""
    nodes, weights = np.polynomial.hermite.hermgauss(36)
    warning = np.sqrt(2.0) * nodes * cfg["warning_sd"]
    weights = weights / np.sqrt(np.pi)
    out = []
    by_env = np.empty((len(cfg["models"]), len(cfg["envs"])))
    ages = np.arange(cfg["max_age"])
    for m in range(len(cfg["models"])):
        for e in range(len(cfg["envs"])):
            h = np.array([(hazard(cfg, m, e, age, warning) * weights).sum()
                          for age in ages])
            by_env[m, e] = 1.0 - np.prod(1.0 - h)
        out.append(float(by_env[m] @ np.asarray(cfg["target_env_p"])))
    return np.asarray(out), by_env


def build(cfg):
    rng = np.random.default_rng(cfg["seed"])
    n = cfg["n_units"]
    model = rng.choice(len(cfg["models"]), n, p=cfg["model_p"])
    env = np.empty(n, dtype=np.int8)
    for m in range(len(cfg["models"])):
        ix = np.flatnonzero(model == m)
        env[ix] = rng.choice(len(cfg["envs"]), len(ix), p=cfg["env_p_by_model"][m])

    early = rng.random(n) < cfg["entry_early_share"]
    late_mean = np.asarray(cfg["entry_late_means"])[model]
    entry = np.where(early, rng.integers(0, 6, n),
                     np.rint(rng.normal(late_mean, cfg["entry_late_sd"], n))).astype(int)
    entry = np.clip(entry, 0, cfg["max_age"] - 8)
    admin = np.minimum(cfg["max_age"], entry + rng.integers(
        cfg["admin_followup_low"], cfg["admin_followup_high"], n))
    epoch = rng.integers(0, len(cfg["epoch_names"]), n)

    records = []
    survived = np.ones(n, dtype=bool)
    failure_age = np.full(n, cfg["max_age"] + 1, dtype=np.int16)
    # Outcomes are generated for all installed units from commissioning.  This
    # makes archive entry genuine delayed entry, not a reset of the time clock.
    for age in range(cfg["max_age"]):
        risk = survived
        ix = np.flatnonzero(risk)
        warning = rng.normal(0.0, cfg["warning_sd"], len(ix))
        y = rng.random(len(ix)) < hazard(cfg, model[ix], env[ix], age, warning)

        observable = (entry[ix] <= age) & (age < admin[ix])
        ox = ix[observable]
        ow = warning[observable]
        oy = y[observable]
        if len(ox):
            p = inclusion_probability(cfg, model[ox], age, ow, epoch[ox])
            chosen = rng.random(len(ox)) < p
            sx = ox[chosen]
            if len(sx):
                records.append(pd.DataFrame({
                    "unit_id": [f"u{v:06d}" for v in sx],
                    "sensor_model": np.asarray(cfg["models"])[model[sx]],
                    "environment": np.asarray(cfg["envs"])[env[sx]],
                    "archive_epoch": np.asarray(cfg["epoch_names"])[epoch[sx]],
                    "entry_age_month": entry[sx],
                    "age_month": np.full(len(sx), age, dtype=np.int16),
                    "warning_index": np.round(ow[chosen], 5),
                    "inspection_probability": np.round(p[chosen], 8),
                    "failed_next_month": oy[chosen].astype(np.int8),
                }))
        failed_ix = ix[y]
        failure_age[failed_ix] = age
        survived[failed_ix] = False

    log = pd.concat(records, ignore_index=True)
    log = log.sort_values(["archive_epoch", "unit_id", "age_month"], kind="stable")
    rates, by_env = true_rates(cfg)
    return log, rates, by_env


def write_csv_deterministic(frame, path, compress=False):
    if compress:
        with open(path, "wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
                gz.write(frame.to_csv(index=False, lineterminator="\n").encode())
    else:
        frame.to_csv(path, index=False, lineterminator="\n")


def write_npz_deterministic(path, **arrays):
    """Write NumPy arrays with pinned ZIP metadata for byte-stable rebuilds."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, value in arrays.items():
            payload = io.BytesIO()
            np.lib.format.write_array(payload, np.asanyarray(value), allow_pickle=False)
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, payload.getvalue())


def main():
    log, rates, by_env = build(CFG)
    print(f"{len(log):,} inspected unit-months from {log.unit_id.nunique():,} archived units")
    naive = log.groupby("sensor_model")["failed_next_month"].mean()
    for i, name in enumerate(CFG["models"]):
        print(f"{name:10s} true60={rates[i]:.5f} raw event/inspection={naive[name]:.5f}")
    if len(sys.argv) < 3:
        return
    data, truth = map(Path, sys.argv[1:3])
    data.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    write_csv_deterministic(log, data / "inspections.csv.gz", True)
    write_csv_deterministic(pd.DataFrame({
        "sensor_model": CFG["models"],
        "release_family": ["analog", "analog", "digital", "digital"],
        "nominal_service_months": [72, 72, 72, 72],
    }), data / "sensor_models.csv")
    write_csv_deterministic(pd.DataFrame({
        "environment": CFG["envs"], "target_weight": CFG["target_env_p"],
    }), data / "standard_fleet.csv")
    write_csv_deterministic(pd.DataFrame({
        "archive_epoch": CFG["epoch_names"],
        "description": ["legacy schedule", "warning pilot", "regional rollout", "current schedule"],
    }), data / "archive_epochs.csv")
    write_npz_deterministic(
        truth / "failure_rates.npz",
        sensor_model=np.asarray(CFG["models"]),
        failure_rate=rates,
        by_environment=by_env,
    )


if __name__ == "__main__":
    main()
