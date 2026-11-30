"""
Predictive models: tree-based methods (plus a linear reference model).

All models are trained on the same random 75% of the rows and scored on the
held-out 25%, so their numbers are comparable and not inflated by
memorisation. Every result is compared with a naive baseline (predict the
mean / the most common class), because a score only means something relative
to what you'd get without a model.

Models
    linear             Ridge regression / logistic regression. The reference
                       point: if trees don't beat it, the relationships are
                       roughly linear and the simpler model should be preferred.
    decision_tree      One shallow tree (depth <= 4). Less accurate, but its
                       if/then rules can be read directly.
    random_forest      Many deep trees on bootstrap samples, averaged. Robust,
                       hard to overfit badly, captures interactions.
    gradient_boosting  Trees added one at a time to fix earlier errors
                       (scikit-learn's histogram gradient boosting). Usually
                       the most accurate on tabular data.
    xgboost            Regularised gradient boosting (XGBoost). Similar to
                       gradient_boosting; often slightly better on larger data.

Feature importance is permutation importance on the test rows: how much the
test score drops when a column is shuffled. It shows what the model relies
on, not the direction of an effect, and not causation.
"""
import time

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             mean_absolute_error, mean_squared_error, r2_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text
from xgboost import XGBClassifier, XGBRegressor

MODELS = ("linear", "decision_tree", "random_forest", "gradient_boosting", "xgboost")
MODEL_LABELS = {
    "linear": "Linear (reference)",
    "decision_tree": "Decision tree",
    "random_forest": "Random forest",
    "gradient_boosting": "Gradient boosting",
    "xgboost": "XGBoost",
}
TEST_SHARE = 0.25
RANDOM_STATE = 0
MAX_TRAIN_ROWS = 50_000        # larger datasets are sampled to keep requests fast
MAX_IMPORTANCE_ROWS = 5_000
MAX_CATEGORIES = 20            # rarer categories are grouped as "infrequent"
MAX_CLASSES = 20
MIN_ROWS = 50
REGRESSION_MIN_UNIQUE = 10     # numeric targets with fewer values are treated as classes
TREE_DEPTH = 4             # shallow enough that the printed rules stay readable


def infer_task(y):
    """'regression' for a numeric target with many values, else 'classification'."""
    if is_numeric_dtype(y) and y.nunique() > REGRESSION_MIN_UNIQUE:
        return "regression"
    return "classification"


def _make_estimator(name, task, n_classes):
    regression = task == "regression"
    if name == "linear":
        return Ridge(alpha=1.0) if regression else LogisticRegression(max_iter=2000)
    if name == "decision_tree":
        cls = DecisionTreeRegressor if regression else DecisionTreeClassifier
        return cls(max_depth=TREE_DEPTH, min_samples_leaf=20, random_state=RANDOM_STATE)
    if name == "random_forest":
        cls = RandomForestRegressor if regression else RandomForestClassifier
        return cls(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE)
    if name == "gradient_boosting":
        cls = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
        return cls(max_iter=300, learning_rate=0.1, random_state=RANDOM_STATE)
    if name == "xgboost":
        common = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                      colsample_bytree=0.8, tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)
        if regression:
            return XGBRegressor(**common)
        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
        return XGBClassifier(objective=objective, **common)
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODELS)}.")


def _pipeline(name, estimator, numeric, categorical):
    categorical_steps = Pipeline([
        ("fill", SimpleImputer(strategy="constant", fill_value="(missing)")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORIES,
                                 sparse_output=False)),
    ])
    if name == "linear":
        numeric_steps = Pipeline([("fill", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    else:
        numeric_steps = "passthrough"   # every tree model here handles missing values itself
    transformers = []
    if numeric:
        transformers.append(("num", numeric_steps, numeric))
    if categorical:
        transformers.append(("cat", categorical_steps, categorical))
    return Pipeline([
        ("prep", ColumnTransformer(transformers, verbose_feature_names_out=False)),
        ("model", estimator),
    ])


def _score(task, model, X, y, n_classes):
    predicted = model.predict(X)
    if task == "regression":
        return {
            "r_squared": float(r2_score(y, predicted)),
            "rmse": float(np.sqrt(mean_squared_error(y, predicted))),
            "mae": float(mean_absolute_error(y, predicted)),
        }
    scores = {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "f1_macro": float(f1_score(y, predicted, average="macro")),
    }
    if len(np.unique(y)) == n_classes:
        probabilities = model.predict_proba(X)
        scores["auc"] = float(roc_auc_score(y, probabilities[:, 1]) if n_classes == 2
                              else roc_auc_score(y, probabilities, multi_class="ovr"))
    return scores


def _primary_metric(task, n_classes):
    if task == "regression":
        return "r_squared"
    return "auc" if n_classes == 2 else "balanced_accuracy"


def train_predictive_models(df, target, features=None, models=("random_forest",), task=None):
    """
    Train and compare predictive models on one held-out split.

    Parameters:
        df:       Dataset; features may be numeric or categorical (text).
        target:   Column to predict.
        features: Predictor columns (default: every other column).
        models:   Names from MODELS.
        task:     'regression' | 'classification' | None (inferred from the target).

    Returns a dict with a comparison table ("models"), the best model's
    feature importance, decision-tree rules when a tree was trained, the
    baseline scores and data notes.
    """
    models = [m for m in dict.fromkeys(models or ["random_forest"])]
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}. Choose from: {', '.join(MODELS)}.")

    if target not in df.columns:
        raise ValueError(f"Column not found: {target}")
    features = [c for c in (features or df.columns) if c != target]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")
    if not features:
        raise ValueError("Provide at least one feature.")

    data = df[[target, *features]].replace([np.inf, -np.inf], np.nan)
    data = data[data[target].notna()]
    rows_dropped = int(len(df) - len(data))
    if len(data) < MIN_ROWS:
        raise ValueError(f"Need at least {MIN_ROWS} rows with a known target; got {len(data)}.")

    task = task or infer_task(data[target])
    if task not in ("regression", "classification"):
        raise ValueError("task must be 'regression' or 'classification'.")

    warnings = []
    if len(data) > MAX_TRAIN_ROWS / (1 - TEST_SHARE):
        data = data.sample(n=int(MAX_TRAIN_ROWS / (1 - TEST_SHARE)), random_state=RANDOM_STATE)
        warnings.append(f"Large dataset: a random sample of {len(data):,} rows was used.")

    X = data[features]
    numeric = [c for c in features if is_numeric_dtype(X[c])]
    categorical = [c for c in features if c not in numeric]
    X = X.astype({c: object for c in categorical})

    if task == "regression":
        if not is_numeric_dtype(data[target]):
            raise ValueError("A regression target must be numeric.")
        y = data[target].astype(float).to_numpy()
        classes, n_classes = None, 0
    else:
        labels = data[target].astype(str)
        classes = sorted(labels.unique())
        n_classes = len(classes)
        if n_classes < 2:
            raise ValueError("The target has only one class.")
        if n_classes > MAX_CLASSES:
            raise ValueError(f"Too many classes ({n_classes}); the maximum is {MAX_CLASSES}.")
        y = labels.map({c: i for i, c in enumerate(classes)}).to_numpy()
        if np.bincount(y).min() < 2:
            raise ValueError("Every class needs at least two rows.")

    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SHARE, random_state=RANDOM_STATE, stratify=stratify)

    # Baseline: what you'd get with no model at all.
    if task == "regression":
        baseline_prediction = np.full(len(y_test), y_train.mean())
        baseline = {
            "description": "Always predict the training mean",
            "r_squared": float(r2_score(y_test, baseline_prediction)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, baseline_prediction))),
            "mae": float(mean_absolute_error(y_test, baseline_prediction)),
        }
    else:
        majority = int(np.bincount(y_train).argmax())
        baseline = {
            "description": f"Always predict the most common class ('{classes[majority]}')",
            "accuracy": float((y_test == majority).mean()),
            "balanced_accuracy": 1 / n_classes,
            "auc": 0.5,
        }

    metric = _primary_metric(task, n_classes)
    rows, fitted = [], {}
    for name in models:
        pipeline = _pipeline(name, _make_estimator(name, task, n_classes), numeric, categorical)
        started = time.perf_counter()
        try:
            pipeline.fit(X_train, y_train)
        except (ValueError, np.linalg.LinAlgError) as error:
            warnings.append(f"{MODEL_LABELS[name]} could not be fitted: {error}")
            continue
        seconds = time.perf_counter() - started
        test = _score(task, pipeline, X_test, y_test, n_classes)
        train = _score(task, pipeline, X_train, y_train, n_classes)
        fitted[name] = pipeline
        rows.append({
            "Model": MODEL_LABELS[name],
            "model_key": name,
            **{f"Test {k.replace('_', ' ')}": v for k, v in test.items()},
            f"Train {metric.replace('_', ' ')}": train.get(metric),
            "Fit seconds": round(seconds, 2),
        })

    if not rows:
        raise ValueError("No model could be fitted. " + " ".join(warnings))

    metric_column = f"Test {metric.replace('_', ' ')}"
    rows.sort(key=lambda r: -(r.get(metric_column) if r.get(metric_column) is not None else -np.inf))
    best_key = rows[0]["model_key"]
    best = fitted[best_key]

    # Permutation importance of the best model, on (a sample of) the test rows.
    sample = min(len(X_test), MAX_IMPORTANCE_ROWS)
    X_imp = X_test.iloc[:sample]
    y_imp = y_test[:sample]
    scoring = "r2" if task == "regression" else ("roc_auc" if n_classes == 2 else "balanced_accuracy")
    importance = permutation_importance(best, X_imp, y_imp, scoring=scoring, n_repeats=5,
                                        random_state=RANDOM_STATE, n_jobs=1)
    importance_table = pd.DataFrame({
        "Feature": features,
        "Importance": importance.importances_mean,
        "Importance SD": importance.importances_std,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)
    positive = importance_table["Importance"].clip(lower=0)
    importance_table["Share %"] = 100 * positive / positive.sum() if positive.sum() > 0 else 0.0

    # Data notes the validation layer and the model both use.
    id_like = [c for c in numeric
               if X[c].nunique() == len(X) and len(X) > 100
               and np.allclose(X[c].dropna() % 1, 0)]
    high_cardinality = [c for c in categorical if X[c].nunique() > MAX_CATEGORIES]
    if id_like:
        warnings.append(f"Columns that look like row IDs: {id_like}. IDs carry no real signal; leave them out.")
    if high_cardinality:
        warnings.append(f"Categories beyond the {MAX_CATEGORIES} most common were grouped together for: {high_cardinality}.")
    missing_features = {c: float(X[c].isna().mean()) for c in features if X[c].isna().any()}

    result = {
        "task": task,
        "target": target,
        "features": features,
        "primary_metric": metric,
        "best_model": MODEL_LABELS[best_key],
        "best_model_key": best_key,
        "best_test_score": rows[0].get(metric_column),
        "models": [{k: v for k, v in r.items() if k != "model_key"} for r in rows],
        "model_keys": [r["model_key"] for r in rows],
        "baseline": baseline,
        "feature_importance": importance_table,
        "observations": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "rows_dropped": rows_dropped,
        "missing_share_by_feature": missing_features,
        "id_like_features": id_like,
        "warnings": warnings,
        "note": "Scores are on held-out test rows. Feature importance = drop in the test score when the "
                "column is shuffled; it shows what the model relies on, not the direction or cause of an effect.",
    }
    if task == "classification":
        counts = pd.Series(y).value_counts(normalize=True).sort_index()
        result["class_shares"] = {classes[i]: float(share) for i, share in counts.items()}

    if "decision_tree" in fitted:
        tree_pipeline = fitted["decision_tree"]
        names = list(tree_pipeline.named_steps["prep"].get_feature_names_out())
        result["decision_tree_rules"] = export_text(
            tree_pipeline.named_steps["model"], feature_names=names, max_depth=TREE_DEPTH,
            class_names=classes if task == "classification" else None, decimals=2)
    return result
