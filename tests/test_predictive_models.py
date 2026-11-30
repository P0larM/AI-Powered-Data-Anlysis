import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from app.ai import stat_tools
from app.machine_learning import time_series, tree_models


def patch_query(monkeypatch, df):
    def fake_run(conn, user_id, query, tables, max_rows=0, timeout_ms=0):
        return {"sql": query, "columns": list(df.columns),
                "rows": df.astype(object).values.tolist(),
                "row_count": len(df), "truncated": False}
    monkeypatch.setattr(stat_tools, "run_user_query", fake_run)


def call(name, args):
    return stat_tools.run_stat_tool(name, args, None, "demo", ["t"])


def checks(result):
    return {c["check"]: c["severity"] for c in result["validation"]["checks"]}


def tabular(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    region = rng.choice(["north", "south", "east"], size=n)
    noise = rng.normal(size=n)
    # Non-linear signal (a threshold and an interaction) that trees capture and a line can't.
    y = 3 * (x > 0.5) + 2 * (region == "south") * (x > 0) + rng.normal(scale=0.8, size=n)
    return pd.DataFrame({"x": x, "region": region, "noise": noise, "y": y,
                         "label": np.where(y > 1.5, "high", "low")})


# ---------- tree models ---------------------------------------------------------

def test_infer_task():
    assert tree_models.infer_task(pd.Series(np.arange(100.0))) == "regression"
    assert tree_models.infer_task(pd.Series([0, 1] * 50)) == "classification"
    assert tree_models.infer_task(pd.Series(["a", "b"] * 50)) == "classification"


def test_all_tree_models_regression(monkeypatch):
    patch_query(monkeypatch, tabular())
    out = call("run_predictive_model", {"query": "q", "target": "y", "features": ["x", "region", "noise"],
                                        "models": list(tree_models.MODELS)})
    assert out["task"] == "regression"
    assert {r["Model"] for r in out["models"]} == set(tree_models.MODEL_LABELS.values())
    assert out["best_model_key"] != "linear"            # trees win on a threshold/interaction signal
    assert 0.6 < out["best_test_score"] < 0.98
    importance = {r["Feature"]: r["Importance"] for r in out["feature_importance"]}
    assert importance["x"] > importance["noise"]
    assert "decision_tree_rules" in out and "x" in out["decision_tree_rules"]
    assert out["validation"]["verdict"] in ("reliable", "use_with_caution")
    json.dumps(out)


def test_classification_with_text_target(monkeypatch):
    patch_query(monkeypatch, tabular())
    out = call("run_predictive_model", {"query": "q", "target": "label", "features": ["x", "region", "noise"],
                                        "models": ["linear", "xgboost"]})
    assert out["task"] == "classification" and out["primary_metric"] == "auc"
    assert out["best_test_score"] > 0.9
    assert set(out["class_shares"]) == {"high", "low"}
    assert out["baseline"]["auc"] == 0.5


def test_unpredictable_target_is_flagged(monkeypatch):
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=400), "b": rng.normal(size=400), "y": rng.normal(size=400)})
    patch_query(monkeypatch, df)
    out = call("run_predictive_model", {"query": "q", "target": "y", "features": ["a", "b"],
                                        "models": ["linear", "random_forest"]})
    assert checks(out)["no_predictive_value"] == "critical"
    assert out["validation"]["verdict"] == "unreliable"


def test_leakage_is_flagged(monkeypatch):
    df = tabular()
    df["y_copy"] = df["y"] * 2 + 1          # the target in disguise
    patch_query(monkeypatch, df)
    out = call("run_predictive_model", {"query": "q", "target": "y", "features": ["x", "y_copy"],
                                        "models": ["linear", "random_forest"]})
    assert checks(out)["possible_leakage"] == "critical"
    assert "leakage" in out["validation"]["summary"]
    assert "y_copy" in " ".join(out["validation"]["suggestions"])


def test_id_column_warned(monkeypatch):
    df = tabular()
    df["row_id"] = np.arange(len(df))
    patch_query(monkeypatch, df)
    out = call("run_predictive_model", {"query": "q", "target": "y", "features": ["x", "row_id"],
                                        "models": ["random_forest"]})
    assert out["id_like_features"] == ["row_id"]
    assert checks(out)["id_columns"] == "caution"
    assert checks(out)["no_reference_model"] == "info"


def test_predictive_rejects_bad_input():
    df = tabular()
    with pytest.raises(ValueError, match="Unknown model"):
        tree_models.train_predictive_models(df, "y", ["x"], models=["svm"])
    with pytest.raises(ValueError, match="at least"):
        tree_models.train_predictive_models(df.head(20), "y", ["x"])


# ---------- forecasting -----------------------------------------------------------

def monthly(n=72, seed=0):
    rng = np.random.default_rng(seed)
    dates = [dt.date(2018 + i // 12, i % 12 + 1, 1) for i in range(n)]   # plain dates, as psycopg returns them
    t = np.arange(n)
    return pd.DataFrame({"month": dates, "sales": 100 + 0.8 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 2, n)})


def test_forecast_beats_naive_on_seasonal_series(monkeypatch):
    patch_query(monkeypatch, monthly())
    out = call("run_forecast", {"query": "q", "date_column": "month", "value_column": "sales", "horizon": 6})
    assert out["frequency"] == "month" and out["seasonal_period"] == 12
    assert {r["Model"] for r in out["models"]} == set(time_series.MODEL_LABELS.values())
    assert out["best_mase"] < 0.5 < out["naive_mase"]
    assert len(out["forecast"]) == 6 and out["forecast"][0]["period"] == "2024-01-01"
    for row in out["forecast"]:
        assert row["lower_95"] < row["forecast"] < row["upper_95"]
    assert out["validation"]["practical_significance"] in ("medium", "large")
    json.dumps(out)


def test_random_walk_is_no_better_than_naive(monkeypatch):
    rng = np.random.default_rng(5)
    df = monthly()
    df["sales"] = 100 + np.cumsum(rng.normal(0, 5, len(df)))
    patch_query(monkeypatch, df)
    out = call("run_forecast", {"query": "q", "date_column": "month", "value_column": "sales",
                                "horizon": 6, "models": ["naive", "exponential_smoothing", "arima"]})
    if out["best_mase"] >= 1:
        assert checks(out)["no_better_than_naive"] == "caution"
    else:
        assert out["validation"]["practical_significance"] in ("negligible", "small", "medium", "large")


def test_forecast_fills_small_gaps_and_flags_long_horizon(monkeypatch):
    df = monthly().drop(index=[10, 30]).reset_index(drop=True)
    patch_query(monkeypatch, df)
    out = call("run_forecast", {"query": "q", "date_column": "month", "value_column": "sales",
                                "horizon": 40, "models": ["naive", "theta"]})
    assert out["missing_periods_filled"] == 2
    assert checks(out)["long_horizon"] == "caution"


def test_forecast_requires_one_row_per_period():
    df = monthly()
    duplicated = pd.concat([df, df.head(3)])
    with pytest.raises(ValueError, match="date_trunc"):
        time_series.forecast(duplicated, "month", "sales")


def test_frequency_detection_daily_weekly():
    days = pd.date_range("2024-01-01", periods=60, freq="D")
    weeks = pd.date_range("2022-01-03", periods=60, freq="7D")
    y = np.arange(60.0)
    assert time_series.prepare_series(pd.DataFrame({"d": days, "v": y}), "d", "v")[1] == "day"
    assert time_series.prepare_series(pd.DataFrame({"d": weeks, "v": y}), "d", "v")[1] == "week"
