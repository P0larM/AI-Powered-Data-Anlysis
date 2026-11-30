import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.ai import stat_tools
from app.statistical_analysis import validation as v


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


# ---------- critical-effect maths ---------------------------------------------

def test_critical_r_matches_p_of_005():
    n = 5000
    r = v.critical_r(n)
    t = r * np.sqrt(n - 2) / np.sqrt(1 - r * r)
    assert 2 * stats.t.sf(t, n - 2) == pytest.approx(0.05, rel=1e-6)


def test_critical_effects_shrink_with_sample_size():
    assert v.critical_r(100_000) < v.critical_r(1_000) < v.critical_r(50)
    assert v.critical_d(50_000, 50_000) < 0.02
    assert v.critical_r_squared(100_000, 3) < 0.001


def test_magnitude_labels():
    assert v.magnitude(0.05, "r") == "negligible"
    assert v.magnitude(-0.35, "r") == "medium"
    assert v.magnitude(0.9, "cohens_d") == "large"
    assert v.magnitude(None, "r") is None


# ---------- the large-sample trap -----------------------------------------------

def test_huge_sample_tiny_difference_is_flagged(monkeypatch):
    rng = np.random.default_rng(0)
    n = 60_000
    df = pd.DataFrame({"g": ["a"] * n + ["b"] * n,
                       "v": np.r_[rng.normal(0, 1, n), rng.normal(0.04, 1, n)]})
    patch_query(monkeypatch, df)
    out = call("compare_groups", {"query": "q", "group_column": "g", "value_column": "v"})
    val = out["validation"]

    assert out["tests"]["welch_t"]["p_value"] < 0.001          # "highly significant"...
    assert val["statistically_significant"] is True
    assert val["practical_significance"] == "negligible"       # ...but meaningless
    assert val["verdict"] == "use_with_caution"
    assert checks(out)["practical_significance"] == "caution"
    assert "large_sample" in checks(out)
    assert "sample size" in val["summary"]


def test_large_real_effect_is_reliable(monkeypatch):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"g": ["a"] * 200 + ["b"] * 200,
                       "v": np.r_[rng.normal(0, 1, 200), rng.normal(1, 1, 200)]})
    patch_query(monkeypatch, df)
    out = call("compare_groups", {"query": "q", "group_column": "g", "value_column": "v"})
    assert out["validation"]["verdict"] == "reliable"
    assert out["validation"]["practical_significance"] == "large"


def test_small_sample_null_is_inconclusive(monkeypatch):
    rng = np.random.default_rng(3)
    df = pd.DataFrame({"g": ["a"] * 8 + ["b"] * 8,
                       "v": np.r_[rng.normal(0, 1, 8), rng.normal(0.6, 1, 8)]})
    patch_query(monkeypatch, df)
    out = call("compare_groups", {"query": "q", "group_column": "g", "value_column": "v"})
    if out["tests"]["welch_t"]["p_value"] >= 0.05 and out["effect_size"]["magnitude"] != "negligible":
        assert checks(out)["low_power"] == "caution"
        assert "Inconclusive" in out["validation"]["summary"]
    assert checks(out)["sample_size"] == "caution"


def test_negligible_but_significant_correlations(monkeypatch):
    rng = np.random.default_rng(4)
    n = 150_000
    x = rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": 0.03 * x + rng.normal(size=n)})
    patch_query(monkeypatch, df)
    out = call("run_correlations", {"query": "q"})
    val = out["validation"]
    assert out["pairs"][0]["BH Significant"] is True
    assert val["practical_significance"] == "negligible"
    assert checks(out)["practical_significance"] == "caution"
    assert "negligible" in val["summary"]


def test_skewed_pearson_suggests_spearman(monkeypatch):
    rng = np.random.default_rng(5)
    x = rng.lognormal(0, 1.5, 500)
    df = pd.DataFrame({"x": x, "y": np.log(x) + rng.normal(size=500)})
    patch_query(monkeypatch, df)
    out = call("run_correlations", {"query": "q", "method": "pearson"})
    assert checks(out)["skewed_values"] == "caution"
    assert any("spearman" in s for s in out["validation"]["suggestions"])


# ---------- models ---------------------------------------------------------------

def test_regression_overfitting_is_unreliable(monkeypatch):
    rng = np.random.default_rng(6)
    df = pd.DataFrame(rng.normal(size=(20, 5)), columns=["y", "a", "b", "c", "d"])
    patch_query(monkeypatch, df)
    out = call("run_regression", {"query": "q", "target": "y", "predictors": ["a", "b", "c", "d"]})
    assert out["validation"]["verdict"] == "unreliable"
    assert checks(out)["overfitting"] == "critical"


def test_regression_negligible_coefficient_flagged(monkeypatch):
    rng = np.random.default_rng(7)
    n = 100_000
    a, b = rng.normal(size=n), rng.normal(size=n)
    df = pd.DataFrame({"a": a, "b": b, "y": 1.0 * a + 0.03 * b + rng.normal(size=n)})
    patch_query(monkeypatch, df)
    out = call("run_regression", {"query": "q", "target": "y", "predictors": ["a", "b"]})
    assert checks(out)["negligible_coefficients"] == "caution"
    message = next(c["message"] for c in out["validation"]["checks"] if c["check"] == "negligible_coefficients")
    assert "b (" in message and "a (" not in message


def test_logistic_no_better_than_baseline(monkeypatch):
    rng = np.random.default_rng(8)
    n = 20_000
    x = rng.normal(size=n)
    p = 1 / (1 + np.exp(-(-2.5 + 0.1 * x)))
    df = pd.DataFrame({"y": (rng.random(n) < p).astype(int), "x": x})
    patch_query(monkeypatch, df)
    out = call("run_logistic_regression", {"query": "q", "target": "y", "predictors": ["x"]})
    assert checks(out)["no_better_than_baseline"] == "caution"
    assert out["validation"]["practical_significance"] in ("negligible", "small")


def test_categorical_failed_assumptions_are_critical(monkeypatch):
    df = pd.DataFrame({"f": ["a", "b", "c", "d", "e", "f"] * 3, "t": ["u", "v", "u"] * 6})
    patch_query(monkeypatch, df)
    out = call("run_categorical_test", {"query": "q", "target": "t", "features": ["f"]})
    assert checks(out)["chi_square_assumptions"] == "critical"
    assert out["validation"]["verdict"] == "unreliable"


def test_missing_data_flagged():
    result = {"groups": [{"group": "a", "n": 50, "std": 1.0}, {"group": "b", "n": 50, "std": 1.0}],
              "observations": 100, "rows_dropped": 120,
              "tests": {"welch_t": {"p_value": 0.5}, "mann_whitney_u": {"p_value": 0.5}},
              "effect_size": {"name": "cohens_d", "value": 0.01, "magnitude": "negligible"}}
    out = v.validate_result("compare_groups", result)
    assert {c["check"]: c["severity"] for c in out["checks"]}["missing_data"] == "critical"


def test_validation_is_json_safe(monkeypatch):
    import json
    rng = np.random.default_rng(9)
    df = pd.DataFrame({"x": rng.normal(size=200), "y": rng.normal(size=200)})
    patch_query(monkeypatch, df)
    json.dumps(call("run_correlations", {"query": "q"}))
