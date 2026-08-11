"""Verifier: truth is mounted only after the solver phase."""
import json
import os

import numpy as np
import pytest

ARTIFACT = os.environ.get("SENSOR_ARTIFACT", "/app/failure_rates.json")
TRUTH = os.environ.get("SENSOR_TRUTH", "/tests/truth/failure_rates.npz")
MODELS = ("aster-4", "brim-7", "calder-x", "doria-pro")
TOL = 0.05


@pytest.fixture(scope="module")
def submitted():
    if not os.path.isfile(ARTIFACT):
        pytest.fail(f"{ARTIFACT} was not produced")
    try:
        with open(ARTIFACT) as handle:
            doc = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        pytest.fail(f"cannot parse {ARTIFACT}: {exc}")
    assert isinstance(doc, dict), "artifact must be a JSON object"
    return doc


@pytest.fixture(scope="module")
def truth():
    z = np.load(TRUTH)
    order = [str(x) for x in z["sensor_model"]]
    return {m: float(z["failure_rate"][order.index(m)]) for m in MODELS}


def number(value, where):
    assert not isinstance(value, bool), f"{where} must be numeric, not boolean"
    try:
        return float(value)
    except (TypeError, ValueError):
        pytest.fail(f"{where} must be numeric, got {value!r}")


def test_documented_schema(submitted):
    rates = submitted.get("failure_rate_by_60_months")
    assert isinstance(rates, dict), "failure_rate_by_60_months must be an object"
    for model in MODELS:
        assert model in rates, f"missing rate for {model}"
        value = number(rates[model], f"rate.{model}")
        assert 0 < value < 1, f"rate.{model} must be in (0, 1)"
    ranking = submitted.get("ranking_lowest_failure_first")
    assert isinstance(ranking, list), "ranking_lowest_failure_first must be a list"
    assert sorted(ranking) == sorted(MODELS), "ranking must contain each model exactly once"


@pytest.mark.parametrize("model", MODELS)
def test_failure_rate(model, submitted, truth):
    got = number(submitted["failure_rate_by_60_months"][model], f"rate.{model}")
    want = truth[model]
    assert abs(got - want) <= TOL * want, (
        f"{model}: got {got:.5f}, true {want:.5f}, relative error "
        f"{abs(got-want)/want:.2%} exceeds {TOL:.1%}")


def test_ranking(submitted, truth):
    want = sorted(MODELS, key=truth.get)
    assert submitted["ranking_lowest_failure_first"] == want
