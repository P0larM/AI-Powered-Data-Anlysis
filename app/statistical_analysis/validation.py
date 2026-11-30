"""
Analysis validation layer.

Every statistics result is checked here before the model sees it. The checks
ask "does this result mean what it appears to mean?", not "did the maths run?":

- Statistical vs. practical significance. With a large sample almost any
  difference gets a tiny p-value. We compute the smallest effect that would
  reach p < 0.05 at this sample size and compare the observed effect to
  conventional magnitude thresholds.
- Power. A non-significant result on a small sample is "no evidence", not
  "no effect".
- Fragile p-values, multiple testing, missing data, disagreement between a
  parametric test and its rank-based counterpart, skew/outliers, unequal
  variances, overfitting, multicollinearity, separation, and models that do
  no better than guessing.

The result is a plain dict (JSON-safe) attached to the tool output as
"validation":

    {
      "verdict": "reliable" | "use_with_caution" | "unreliable",
      "statistically_significant": bool | None,
      "practical_significance": "negligible" | "small" | "medium" | "large" | None,
      "summary": "one sentence the model should build its answer around",
      "checks": [{"check", "severity": "info"|"caution"|"critical", "message"}],
      "suggestions": ["concrete next steps using the available tools"],
    }
"""
import math

import numpy as np
from scipy import stats

ALPHA = 0.05
SMALL_SAMPLE = 30
LARGE_SAMPLE = 10_000
FRAGILE_P = 0.01            # 0.01 <= p < 0.05 counts as fragile
MISSING_CAUTION = 0.05      # share of rows dropped
MISSING_CRITICAL = 0.40
SKEW_LIMIT = 2.0
VARIANCE_RATIO_LIMIT = 4.0
GROUP_IMBALANCE_LIMIT = 10.0
MIN_OBS_PER_PREDICTOR = 10
MAX_PAIRS_LISTED = 5
V_COLUMN = "Cramer's V"

# Conventional magnitude thresholds: (small, medium, large) lower bounds.
THRESHOLDS = {
    "r": (0.1, 0.3, 0.5),
    "cohens_d": (0.2, 0.5, 0.8),
    "eta_squared": (0.01, 0.06, 0.14),
    "r_squared": (0.02, 0.13, 0.26),   # Cohen's f2 = 0.02 / 0.15 / 0.35
    "auc_gain": (0.1, 0.2, 0.3),       # AUC - 0.5
    "std_beta": (0.1, 0.3, 0.5),
    "prediction_r2": (0.05, 0.2, 0.5),   # held-out R-squared of a predictive model
    "balanced_gain": (0.1, 0.25, 0.5),   # balanced accuracy above chance, scaled to 0..1
    "forecast_gain": (0.05, 0.15, 0.3),  # 1 - MASE: error reduction versus the naive forecast
}

_SEVERITY_RANK = {"info": 0, "caution": 1, "critical": 2}


def magnitude(value, kind, scale=1.0):
    """'negligible' | 'small' | 'medium' | 'large' for an effect size."""
    if value is None or not math.isfinite(value):
        return None
    value = abs(value)
    labels = ("negligible", "small", "medium")
    for limit, label in zip(THRESHOLDS[kind], labels):
        if value < limit * scale:
            return label
    return "large"


# ---------- smallest "significant" effect at a given sample size ----------

def critical_r(n, alpha=ALPHA):
    if n is None or n <= 3:
        return None
    t = stats.t.ppf(1 - alpha / 2, n - 2)
    return float(t / math.sqrt(t * t + n - 2))


def critical_d(n1, n2, alpha=ALPHA):
    if min(n1, n2) < 2:
        return None
    t = stats.t.ppf(1 - alpha / 2, n1 + n2 - 2)
    return float(t * math.sqrt(1 / n1 + 1 / n2))


def critical_eta_squared(n, k, alpha=ALPHA):
    if n - k < 1 or k < 2:
        return None
    f = stats.f.ppf(1 - alpha, k - 1, n - k)
    return float(f * (k - 1) / (f * (k - 1) + n - k))


def critical_r_squared(n, predictors, alpha=ALPHA):
    df_resid = n - predictors - 1
    if df_resid < 1 or predictors < 1:
        return None
    f = stats.f.ppf(1 - alpha, predictors, df_resid)
    return float(f * predictors / (f * predictors + df_resid))


def critical_cramers_v(n, dof, min_dimension, alpha=ALPHA):
    if n <= 0 or dof < 1 or min_dimension < 1:
        return None
    return float(math.sqrt(stats.chi2.ppf(1 - alpha, dof) / (n * min_dimension)))


# ---------- report builder ----------------------------------------------------

class _Report:
    def __init__(self):
        self.checks = []
        self.suggestions = []
        self.significant = None
        self.practical = None
        self.summary = None

    def add(self, check, severity, message):
        self.checks.append({"check": check, "severity": severity, "message": message})

    def suggest(self, text):
        if text not in self.suggestions:
            self.suggestions.append(text)

    def finish(self):
        worst = max((_SEVERITY_RANK[c["severity"]] for c in self.checks), default=0)
        verdict = ("reliable", "use_with_caution", "unreliable")[worst]
        self.checks.sort(key=lambda c: -_SEVERITY_RANK[c["severity"]])
        summary = self.summary
        if summary is None:
            summary = {
                "reliable": "No integrity problems found.",
                "use_with_caution": "Usable, but state the caveats below.",
                "unreliable": "Do not present this result as a finding; explain the problem instead.",
            }[verdict]
        return {
            "verdict": verdict,
            "statistically_significant": self.significant,
            "practical_significance": self.practical,
            "summary": summary,
            "checks": self.checks,
            "suggestions": self.suggestions,
        }


def _fmt(value, digits=3):
    return f"{value:.{digits}g}" if isinstance(value, (int, float)) and math.isfinite(value) else "n/a"


def _num(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) else None


# ---------- shared checks -----------------------------------------------------

def _check_sample_size(report, n, minimum_effect_text=None):
    if n is None:
        return
    if n < SMALL_SAMPLE:
        report.add("sample_size", "caution",
                   f"Small sample (n = {n}). Estimates are imprecise and the test has little power.")
    elif n >= LARGE_SAMPLE:
        text = f"Large sample (n = {n:,}): even trivial effects reach p < 0.05, so judge the result by its effect size, not its p-value."
        if minimum_effect_text:
            text += f" At this size, {minimum_effect_text} is already 'significant'."
        report.add("large_sample", "info", text)


def _check_missing(report, rows_dropped, observations):
    if not rows_dropped or observations is None:
        return
    total = rows_dropped + observations
    share = rows_dropped / total if total else 0
    if share >= MISSING_CRITICAL:
        report.add("missing_data", "critical",
                   f"{share:.0%} of rows ({rows_dropped:,}) were dropped for missing values. "
                   "The remaining rows may not represent the data; results could be biased.")
        report.suggest("Check how the missing rows differ from the rest (e.g. compare their counts by group with run_sql) before drawing conclusions.")
    elif share >= MISSING_CAUTION:
        report.add("missing_data", "caution",
                   f"{share:.0%} of rows ({rows_dropped:,}) were dropped for missing values; "
                   "if they are missing for a reason, the result may be biased.")


def _check_significance_vs_effect(report, p, effect_label, effect_text, minimum_text, n):
    """The core check: statistical significance vs. practical importance."""
    significant = p is not None and p < ALPHA
    report.significant = significant if p is not None else None
    practical = report.practical

    if significant and practical == "negligible":
        report.add("practical_significance", "caution",
                   f"Statistically significant (p = {_fmt(p)}) but the effect is negligible ({effect_text}). "
                   + (f"With n = {n:,}, {minimum_text} would already be significant; " if minimum_text and n else "")
                   + "the small p-value reflects the sample size, not an important effect.")
        report.summary = (f"Significant only because of the sample size: the {effect_label} is negligible "
                          f"({effect_text}). Report it as no meaningful effect.")
    elif significant and practical == "small":
        report.add("practical_significance", "info",
                   f"Significant, and the effect is small ({effect_text}). Real, but modest in practice.")
        report.summary = f"A real but small effect ({effect_text})."
    elif significant and practical in ("medium", "large"):
        report.summary = f"A significant, {practical} effect ({effect_text})."
    elif p is not None and not significant:
        if practical in ("small", "medium", "large") and n is not None and n < 1000:
            report.add("low_power", "caution",
                       f"Not significant (p = {_fmt(p)}), yet the observed effect is {practical} ({effect_text}). "
                       f"The sample (n = {n:,}) may be too small to detect it. This is absence of evidence, not evidence of no effect.")
            report.summary = (f"Inconclusive: a {practical} effect was observed but the sample is too small to confirm it.")
        else:
            report.summary = f"No significant effect, and the observed effect is {practical or 'unclear'} ({effect_text})."

    if significant and FRAGILE_P <= p < ALPHA:
        report.add("fragile_p_value", "caution",
                   f"p = {_fmt(p)} is just under 0.05. A result this close to the threshold often fails to replicate "
                   "and would not survive a stricter threshold or a correction for multiple questions.")


def _skewed_columns(df, columns):
    out = []
    if df is None:
        return out
    for column in columns:
        if column not in df.columns:
            continue
        values = np.asarray(df[column], dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < 8 or np.ptp(values) == 0 or len(np.unique(values)) <= 2:
            continue
        skew = float(stats.skew(values))
        if abs(skew) > SKEW_LIMIT:
            out.append((column, skew))
    return out


# ---------- per-tool validators ------------------------------------------------

def _validate_compare_groups(report, result, df, args):
    groups = result.get("groups") or []
    sizes = [g["n"] for g in groups if isinstance(g.get("n"), int)]
    n = _num(result.get("observations"))
    tests = result.get("tests") or {}
    effect = result.get("effect_size") or {}
    effect_value = _num(effect.get("value"))
    report.practical = effect.get("magnitude") if effect.get("magnitude") != "undefined" else None

    two_groups = "welch_t" in tests
    if two_groups:
        primary, secondary = tests.get("welch_t", {}), tests.get("mann_whitney_u", {})
        names = ("Welch t-test", "Mann-Whitney test")
        minimum = critical_d(*sizes) if len(sizes) == 2 else None
        min_text = f"|d| = {_fmt(minimum, 2)}" if minimum else None
        effect_text = f"Cohen's d = {_fmt(effect_value, 2)}"
    else:
        primary, secondary = tests.get("anova_f", {}), tests.get("kruskal_wallis", {})
        names = ("ANOVA", "Kruskal-Wallis test")
        minimum = critical_eta_squared(int(n), len(sizes)) if n else None
        min_text = f"eta squared = {_fmt(minimum, 2)}" if minimum else None
        effect_text = f"eta squared = {_fmt(effect_value, 2)}"

    _check_sample_size(report, int(n) if n else None, min_text and f"a difference of {min_text}")
    _check_missing(report, result.get("rows_dropped") or 0, int(n) if n else None)
    p = _num(primary.get("p_value"))
    _check_significance_vs_effect(report, p, "difference between groups", effect_text, min_text, int(n) if n else None)

    rank_p = _num(secondary.get("p_value"))
    if p is not None and rank_p is not None and (p < ALPHA) != (rank_p < ALPHA):
        report.add("test_disagreement", "caution",
                   f"The {names[0]} (p = {_fmt(p)}) and the {names[1]} (p = {_fmt(rank_p)}) disagree. "
                   "This usually means skew or outliers are driving the result; the rank-based test is the safer one to trust.")
        report.suggest(f"Lead with the {names[1]} result and compare medians, not means.")

    if sizes and min(sizes) < SMALL_SAMPLE:
        report.add("small_groups", "caution",
                   f"At least one group has fewer than {SMALL_SAMPLE} observations (smallest n = {min(sizes)}).")
    if sizes and min(sizes) > 0 and max(sizes) / min(sizes) > GROUP_IMBALANCE_LIMIT:
        report.add("group_imbalance", "info",
                   f"Group sizes are very unequal ({min(sizes):,} vs {max(sizes):,}); the smallest group limits precision.")

    stds = [g["std"] for g in groups if _num(g.get("std"))]
    if not two_groups and len(stds) >= 2 and min(stds) > 0 and (max(stds) / min(stds)) ** 2 > VARIANCE_RATIO_LIMIT:
        report.add("unequal_variances", "caution",
                   "Group variances differ by more than a factor of 4, which violates an ANOVA assumption; "
                   "rely on the Kruskal-Wallis result.")

    value_column = (args or {}).get("value_column")
    skewed = _skewed_columns(df, [value_column] if value_column else [])
    if skewed:
        report.add("skewed_values", "info",
                   f"'{value_column}' is heavily skewed (skewness {skewed[0][1]:.1f}); medians describe the groups better than means.")


def _validate_correlations(report, result, df, args):
    pairs = result.get("pairs") or []
    method = result.get("method", "pearson")
    tested = result.get("pairs_tested", len(pairs))
    if not pairs:
        report.summary = "No correlations could be computed."
        return

    n_max = max((p.get("Observations") or 0) for p in pairs)
    minimum = critical_r(n_max)
    _check_sample_size(report, n_max, minimum and f"|r| = {_fmt(minimum, 2)}")

    sig_col = "BH Significant"
    significant = [p for p in pairs if p.get(sig_col)]
    negligible_sig = [p for p in significant if magnitude(_num(p.get("Correlation")), "r") == "negligible"]
    raw_only = [p for p in pairs if (_num(p.get("P-value")) or 1) < ALPHA and not p.get(sig_col)]
    meaningful = [p for p in significant if p not in negligible_sig]

    top = pairs[0]
    r_top = _num(top.get("Correlation"))
    report.significant = bool(significant)
    report.practical = magnitude(r_top, "r")

    def label(p):
        return f"{p['Variable 1']}~{p['Variable 2']} (r = {_fmt(_num(p.get('Correlation')), 2)})"

    if negligible_sig:
        listed = ", ".join(label(p) for p in negligible_sig[:MAX_PAIRS_LISTED])
        report.add("practical_significance", "caution",
                   f"{len(negligible_sig)} significant pair(s) have negligible correlations (|r| < 0.1): {listed}. "
                   + (f"With n = {n_max:,}, any |r| above {_fmt(minimum, 2)} is significant. " if minimum else "")
                   + "Treat these as no meaningful relationship.")
    if raw_only:
        report.add("multiple_testing", "info",
                   f"{len(raw_only)} pair(s) are significant only before correcting for the {tested} tests run; "
                   "they are likely false positives.")

    if meaningful:
        report.summary = (f"{len(meaningful)} of {tested} pairs show a correlation that is both significant and "
                          f"at least small; the strongest is {label(meaningful[0])}.")
    elif significant:
        report.summary = (f"Some pairs are significant, but every one of them is negligible in size. "
                          "There is no practically meaningful correlation.")
    else:
        report.summary = f"No pair is significant after correction for {tested} tests."

    if method == "pearson":
        columns = {p["Variable 1"] for p in pairs} | {p["Variable 2"] for p in pairs}
        skewed = _skewed_columns(df, sorted(columns))
        if skewed:
            names = ", ".join(f"{c} ({s:.1f})" for c, s in skewed)
            report.add("skewed_values", "caution",
                       f"Pearson correlation is sensitive to skew and outliers, and these columns are heavily skewed: {names}.")
            report.suggest("Re-run run_correlations with method 'spearman' and report it alongside (or instead of) Pearson.")


def _validate_categorical(report, result, df, args):
    rows = result.get("results") or []
    if not rows:
        report.summary = "No features could be tested."
        return
    target = (args or {}).get("target")

    def v_details(row):
        n = row.get("Observations") or 0
        feature = row.get("Feature")
        if df is not None and target in df.columns and feature in df.columns:
            sub = df[[feature, target]].dropna()
            r, c = sub[feature].nunique(), sub[target].nunique()
        else:
            r = c = 2
        dmin = max(min(r, c) - 1, 1)
        dof = max((r - 1) * (c - 1), 1)
        return n, dmin, dof

    n_max = max((r.get("Observations") or 0) for r in rows)
    _, dmin0, dof0 = v_details(rows[0])
    minimum = critical_cramers_v(n_max, dof0, dmin0)
    _check_sample_size(report, n_max, minimum and f"Cramer's V = {_fmt(minimum, 2)}")

    def v_magnitude(row):
        _, dmin, _ = v_details(row)
        # Cohen's w thresholds shrink as the table gets wider.
        return magnitude(_num(row.get(V_COLUMN)), "r", scale=1 / math.sqrt(dmin))

    significant = [r for r in rows if r.get("BH Significant")]
    negligible_sig = [r for r in significant if v_magnitude(r) == "negligible"]
    failed = [r["Feature"] for r in rows if r.get("Assumptions Met") is False]

    report.significant = bool(significant)
    report.practical = v_magnitude(rows[0])

    if negligible_sig:
        listed = ", ".join(f"{r['Feature']} (V = {_fmt(_num(r.get(V_COLUMN)), 2)})"
                           for r in negligible_sig[:MAX_PAIRS_LISTED])
        report.add("practical_significance", "caution",
                   f"{len(negligible_sig)} significant feature(s) have a negligible association: {listed}. "
                   "Their small p-values come from the sample size.")
    if failed:
        severity = "critical" if rows[0].get("Feature") in failed else "caution"
        report.add("chi_square_assumptions", severity,
                   f"Expected cell counts are too small for the chi-square test for: {', '.join(failed)}. "
                   "Their p-values are unreliable.")
        report.suggest("Merge rare categories in SQL (e.g. CASE WHEN ... ELSE 'Other' END) and re-run run_categorical_test.")

    meaningful = [r for r in significant if r not in negligible_sig]
    if meaningful:
        best = meaningful[0]
        report.summary = (f"{len(meaningful)} feature(s) have an association that is both significant and at least small; "
                          f"the strongest is {best['Feature']} (V = {_fmt(_num(best.get(V_COLUMN)), 2)}).")
    elif significant:
        report.summary = "Associations are significant but negligible in size; none is practically meaningful."
    else:
        report.summary = "No feature is significantly associated with the target after correction."


def _standardized_slopes(df, target, predictors, coefficients, logistic=False):
    """Per-SD effect of each predictor: std beta (linear) or log-odds per SD (logistic)."""
    if df is None:
        return {}
    columns = [target, *predictors]
    if any(c not in df.columns for c in columns):
        return {}
    data = df[columns].apply(lambda s: np.asarray(s, dtype=float)).replace([np.inf, -np.inf], np.nan).dropna()
    if data.empty:
        return {}
    sd_y = float(data[target].std(ddof=1))
    out = {}
    for row in coefficients:
        term = row.get("Term")
        coef = _num(row.get("Coefficient"))
        if term not in predictors or coef is None:
            continue
        sd_x = float(data[term].std(ddof=1))
        if logistic:
            out[term] = coef * sd_x
        elif sd_y > 0:
            out[term] = coef * sd_x / sd_y
    return out


def _check_negligible_terms(report, coefficients, per_sd, describe):
    negligible = []
    for row in coefficients:
        term = row.get("Term")
        p = _num(row.get("P-value"))
        if term in per_sd and p is not None and p < ALPHA and magnitude(per_sd[term], "std_beta") == "negligible":
            negligible.append(f"{term} ({describe(per_sd[term])})")
    if negligible:
        report.add("negligible_coefficients", "caution",
                   f"Significant but negligible per standard deviation of the predictor: {', '.join(negligible[:MAX_PAIRS_LISTED])}. "
                   "Don't present these as important drivers.")


def _check_vif(report, vif):
    high = [f"{k} ({_fmt(v, 2)})" for k, v in (vif or {}).items() if _num(v) and v > 10]
    if high:
        report.add("multicollinearity", "caution",
                   f"Strongly overlapping predictors (VIF > 10): {', '.join(high)}. Their individual coefficients and "
                   "p-values are unstable and can't be interpreted separately.")
        report.suggest("Drop or combine one of the overlapping predictors and re-run the model.")


def _validate_regression(report, result, df, args):
    n = _num(result.get("observations"))
    n = int(n) if n else None
    predictors = list((args or {}).get("predictors") or [])
    if isinstance(predictors, str):
        predictors = [predictors]
    k = len(predictors)
    r2 = _num(result.get("r_squared"))
    adj = _num(result.get("adjusted_r_squared"))
    minimum = critical_r_squared(n, k) if n else None
    min_text = f"R-squared = {_fmt(minimum, 2)}" if minimum else None

    report.practical = magnitude(r2, "r_squared")
    _check_sample_size(report, n, min_text)
    _check_missing(report, result.get("rows_dropped") or 0, n)
    _check_significance_vs_effect(report, _num(result.get("f_p_value")), "model's explanatory power",
                                  f"R-squared = {_fmt(r2, 2)}", min_text, n)

    if n and k and n / k < MIN_OBS_PER_PREDICTOR:
        report.add("overfitting", "critical",
                   f"Only {n / k:.1f} observations per predictor (at least {MIN_OBS_PER_PREDICTOR} needed). "
                   "The model is likely overfitted and its coefficients unreliable.")
        report.suggest("Use fewer predictors.")
    if r2 is not None and adj is not None and r2 - adj > 0.05:
        report.add("adjusted_r_squared_gap", "caution",
                   f"Adjusted R-squared ({_fmt(adj, 2)}) is well below R-squared ({_fmt(r2, 2)}): some predictors add little.")

    _check_vif(report, result.get("vif"))
    coefficients = result.get("coefficients") or []
    per_sd = _standardized_slopes(df, (args or {}).get("target"), predictors, coefficients)
    _check_negligible_terms(report, coefficients, per_sd, lambda b: f"standardized beta = {b:.3f}")

    bp = _num(result.get("breusch_pagan_p_value"))
    if bp is not None and bp < ALPHA:
        report.add("heteroscedasticity", "info",
                   "Residual spread is uneven (Breusch-Pagan p < 0.05). The robust (HC3) standard errors used here already account for this.")


def _validate_logistic(report, result, df, args):
    n = _num(result.get("observations"))
    n = int(n) if n else None
    predictors = list((args or {}).get("predictors") or [])
    if isinstance(predictors, str):
        predictors = [predictors]
    auc = _num(result.get("auc"))
    events = result.get("events") or 0
    rarer = min(events, (n or 0) - events)

    report.practical = magnitude(auc - 0.5 if auc is not None else None, "auc_gain")
    _check_sample_size(report, n)
    _check_missing(report, result.get("rows_dropped") or 0, n)
    _check_significance_vs_effect(report, _num(result.get("likelihood_ratio_p_value")),
                                  "model's predictive power", f"AUC = {_fmt(auc, 2)}", None, n)

    accuracy = _num(result.get("accuracy"))
    baseline = _num(result.get("baseline_accuracy"))
    if accuracy is not None and baseline is not None and accuracy - baseline < 0.01:
        report.add("no_better_than_baseline", "caution",
                   f"Accuracy ({accuracy:.1%}) is no better than always guessing the most common outcome ({baseline:.1%}). "
                   "At the 50% cut-off it adds nothing as a classifier; AUC only shows how well it ranks cases.")
    if predictors and rarer / len(predictors) < MIN_OBS_PER_PREDICTOR:
        report.add("events_per_predictor", "critical",
                   f"Only {rarer / len(predictors):.1f} cases of the rarer outcome per predictor (at least {MIN_OBS_PER_PREDICTOR} needed); "
                   "odds ratios are unstable.")
        report.suggest("Use fewer predictors.")

    coefficients = result.get("coefficients") or []
    if any(abs(_num(r.get("Coefficient")) or 0) > 15 for r in coefficients):
        report.add("separation", "critical",
                   "Very large coefficients suggest a predictor almost perfectly separates the outcomes; the odds ratios are meaningless.")
        report.suggest("Find the predictor that perfectly predicts the outcome (check a crosstab with run_sql) and remove it.")

    _check_vif(report, result.get("vif"))
    per_sd = _standardized_slopes(df, (args or {}).get("target"), predictors, coefficients, logistic=True)
    _check_negligible_terms(report, coefficients, per_sd,
                            lambda b: f"odds ratio per SD = {math.exp(b):.3f}")


def _validate_predictive(report, result, df, args):
    task = result.get("task")
    metric = result.get("primary_metric")
    rows = result.get("models") or []
    score = _num(result.get("best_test_score"))
    n = result.get("observations") or 0
    test_rows = result.get("test_rows") or 0
    keys = result.get("model_keys") or []
    best_key = result.get("best_model_key")
    best_label = result.get("best_model", "the model")
    if not rows or score is None:
        report.summary = "No model produced a test score."
        return
    report.significant = None   # predictive models are judged on held-out accuracy, not p-values

    # How much better than no model at all?
    if task == "regression":
        report.practical = magnitude(score, "prediction_r2")
        effect_text = f"test R-squared = {score:.3f}"
        useless = score < 0.01
    elif metric == "auc":
        report.practical = magnitude(score - 0.5, "auc_gain")
        effect_text = f"test AUC = {score:.3f}"
        useless = score < 0.55
    else:
        k = max(len(result.get("class_shares") or {}), 2)
        gain = (score - 1 / k) / (1 - 1 / k)
        report.practical = magnitude(gain, "balanced_gain")
        effect_text = f"test balanced accuracy = {score:.3f} (chance = {1 / k:.3f})"
        useless = gain < 0.05

    if useless:
        report.add("no_predictive_value", "critical",
                   f"The best model ({best_label}, {effect_text}) predicts no better than the baseline. "
                   "These features carry little information about the target.")
        report.summary = f"No useful predictive power ({effect_text}); the features don't predict the target."
        report.suggest("Say the target can't be predicted from these columns, or try other features.")
    else:
        report.summary = f"{best_label} predicts best, with {report.practical} predictive power ({effect_text})."

    if task == "classification":
        best_row = rows[0]
        accuracy = _num(best_row.get("Test accuracy"))
        base_accuracy = _num((result.get("baseline") or {}).get("accuracy"))
        if accuracy is not None and base_accuracy is not None and accuracy - base_accuracy < 0.01 and not useless:
            report.add("accuracy_vs_baseline", "caution",
                       f"Accuracy ({accuracy:.1%}) is no better than always guessing the most common class "
                       f"({base_accuracy:.1%}); report balanced accuracy or AUC instead.")
        shares = list((result.get("class_shares") or {}).values())
        if shares and min(shares) < 0.1:
            report.add("class_imbalance", "caution",
                       f"The rarest class is only {min(shares):.1%} of rows, so plain accuracy is misleading; "
                       "rely on balanced accuracy and AUC.")

    # Leakage: a near-perfect score usually means the answer is hidden in a feature.
    importance = result.get("feature_importance") or []
    top = importance[0] if importance else {}
    leak_threshold = 0.98 if task == "regression" else 0.99
    if score >= leak_threshold:
        report.add("possible_leakage", "critical",
                   f"Near-perfect test score ({effect_text}). Real-world data is rarely this predictable; "
                   f"a feature probably contains the answer (the target in disguise, or something recorded after the outcome)"
                   + (f". The top feature is '{top.get('Feature')}'." if top else "."))
        report.suggest(f"Check whether '{top.get('Feature', 'the top feature')}' is derived from the target; drop it and re-run.")
        report.summary = (f"Suspiciously perfect ({effect_text}): likely data leakage. Don't present this as "
                          "real predictive power until the top features are checked.")
    elif _num(top.get("Share %")) and top["Share %"] > 70:
        report.add("single_feature_dominates", "caution",
                   f"The model relies mostly on one column, '{top['Feature']}' ({top['Share %']:.0f}% of importance). "
                   "Make sure it isn't a proxy for the target.")

    # Overfitting: compare the train and test scores of the best model.
    label = metric.replace("_", " ") if metric else ""
    train = _num(rows[0].get(f"Train {label}"))
    if train is not None and train - score > 0.1:
        report.add("overfitting", "caution",
                   f"{best_label} scores {train:.3f} on training rows but {score:.3f} on new rows: it memorises "
                   "part of the training data. Trust the test score only.")

    if n < 200:
        report.add("sample_size", "caution",
                   f"Only {n} rows. Tree models need a few hundred rows or more; the test score rests on just {test_rows} rows and is imprecise.")
    elif test_rows < 100:
        report.add("small_test_set", "caution", f"The test score is based on only {test_rows} rows.")

    if result.get("id_like_features"):
        report.add("id_columns", "caution",
                   f"Columns that look like row IDs were used as features: {result['id_like_features']}. Leave them out.")
        report.suggest("Re-run without the ID-like columns.")

    # Do the trees earn their complexity over the linear reference?
    if "linear" in keys and best_key and best_key != "linear":
        linear_row = rows[keys.index("linear")]
        linear_score = _num(linear_row.get(f"Test {label}"))
        if linear_score is not None and score - linear_score < 0.01:
            report.add("no_gain_over_linear", "info",
                       f"{best_label} beats the linear model by less than 0.01 ({score:.3f} vs {linear_score:.3f}); "
                       "the simpler, more interpretable linear model is just as good.")
    elif "linear" not in keys:
        report.add("no_reference_model", "info",
                   "No linear model was trained for comparison, so we can't tell whether trees add anything over a simple model.")

    heavy_missing = {k: v for k, v in (result.get("missing_share_by_feature") or {}).items() if v > 0.3}
    if heavy_missing:
        report.add("missing_features", "info",
                   "Mostly-missing features: " + ", ".join(f"{k} ({v:.0%})" for k, v in heavy_missing.items()) + ".")


def _validate_forecast(report, result, df, args):
    rows = result.get("models") or []
    best_mase = _num(result.get("best_mase"))
    n = result.get("observations") or 0
    holdout = result.get("holdout_periods") or 0
    horizon = result.get("horizon") or 0
    m = result.get("seasonal_period") or 0
    frequency = result.get("frequency", "period")
    best = result.get("best_model", "the model")
    report.significant = None

    if best_mase is not None:
        report.practical = magnitude(1 - best_mase, "forecast_gain") if best_mase < 1 else "negligible"
        if best_mase >= 1:
            report.add("no_better_than_naive", "caution",
                       f"No model beat the naive forecast on the hold-out (best MASE = {best_mase:.2f}). "
                       "The series looks close to a random walk; the forecast is little better than 'same as last time'.")
            report.summary = "No model beats simply repeating the last value; treat the forecast as a rough guide only."
        else:
            report.summary = (f"{best} forecasts best, with errors {1 - best_mase:.0%} smaller than the naive "
                              f"method's on the hold-out (MASE = {best_mase:.2f}).")

    if holdout < 4:
        report.add("short_holdout", "caution",
                   f"Models were compared on only {holdout} {frequency}(s), so the choice of best model is shaky.")
    if m and n < 2 * m:
        report.add("short_series", "caution",
                   f"Fewer than two full seasons of data ({n} {frequency}s, season = {m}); seasonality can't be checked.")
    elif n < 24:
        report.add("short_series", "caution", f"Only {n} {frequency}s of history; forecasts are uncertain.")
    if horizon > max(holdout, 1) * 2 or horizon > n / 3:
        report.add("long_horizon", "caution",
                   f"The forecast runs {horizon} {frequency}s ahead, well beyond what was tested ({holdout}). "
                   "Accuracy drops the further out you go; the later values are extrapolation.")

    ljung = _num(result.get("residual_ljung_box_p_value"))
    if ljung is not None and ljung < ALPHA:
        report.add("residual_autocorrelation", "caution",
                   f"The chosen model leaves a pattern in its errors (Ljung-Box p = {_fmt(ljung)}); "
                   "it misses some structure, so its intervals are probably too narrow.")

    forecast = result.get("forecast") or []
    level = abs(_num(result.get("series_mean")) or 0)
    if forecast and level > 0:
        last = forecast[-1]
        lower, upper = _num(last.get("lower_95")), _num(last.get("upper_95"))
        if lower is not None and upper is not None and (upper - lower) / level > 1:
            report.add("wide_intervals", "info",
                       f"By the end of the horizon the 95% interval ({_fmt(lower)} to {_fmt(upper)}) is wider than the "
                       "series' typical level: the forecast is very uncertain that far out.")
    if result.get("missing_periods_filled"):
        report.add("filled_gaps", "info",
                   f"{result['missing_periods_filled']} missing {frequency}(s) were filled by interpolation.")


_VALIDATORS = {
    "run_predictive_model": _validate_predictive,
    "run_forecast": _validate_forecast,
    "compare_groups": _validate_compare_groups,
    "run_correlations": _validate_correlations,
    "run_categorical_test": _validate_categorical,
    "run_regression": _validate_regression,
    "run_logistic_regression": _validate_logistic,
}


def validate_result(tool, result, df=None, args=None):
    """
    Check one statistics result for problems with its integrity.

    Parameters:
        tool:   Tool name (see app/ai/stat_tools.py).
        result: The JSON-safe tool output.
        df:     The DataFrame that was analysed (optional; enables data checks).
        args:   The tool arguments (column names).
    """
    report = _Report()
    validator = _VALIDATORS.get(tool)
    if validator is not None:
        validator(report, result, df, args or {})
    return report.finish()
