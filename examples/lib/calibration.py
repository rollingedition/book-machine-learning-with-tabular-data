"""Calibration, thresholds and the value of a call: the shared code of chapter 8.

`bins_by_hand` groups probabilities into equal-width bins and reports each bin's mean prediction against its observed
rate. `expected_value` and `value_by_threshold` score a rule that calls every client at or above a threshold, in
illustrative units: 8 per subscription found, minus 1 per call. `top_share` scores the top share of calls by
probability, a budget rather than a threshold. `calibrate` fits a calibrator on a frozen, already fitted model.
`balanced_logistic` and `smote_pipeline` are the two resampling variants of the chapter-5 logistic regression.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline as ResamplingPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.frozen import FrozenEstimator
from sklearn.preprocessing import FunctionTransformer

from lib.data import CATEGORICAL, NUMERIC
from lib.features import onehot_scaled_pipeline
from lib import report
from lib.intervals import established, paired_interval
from lib.linear import FINAL_ALPHA, forward_rows, forward_scores, make_final_logistic
from lib.metrics import brier_by_hand, budget_size, log_loss_by_hand, roc_auc_by_hand, within_month
from lib.splits import FORWARD_MONTHS

VALUE_PER_SUBSCRIPTION = 8  # illustrative units: what one subscription found is worth
COST_PER_CALL = 1  # illustrative units: what one call costs
BREAK_EVEN = COST_PER_CALL / VALUE_PER_SUBSCRIPTION  # 0.125: a call pays when its probability is above this
CALIBRATION_METHODS = ("sigmoid", "isotonic", "temperature")  # the order a tie is settled in: simplest first


def bins_by_hand(p, y, n_bins=10):
    """Return `(lower, upper, calls, mean predicted, observed rate)` for each equal-width bin of [0, 1] that holds a call.

    The bins are `[0, 0.1)`, `[0.1, 0.2)` and so on, and the last one includes 1. Bins with no call are left out, in
    order. The mean predicted is the mean probability of the calls in the bin; the observed rate is the share of them
    that subscribed.
    """
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    which = np.minimum((p * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        inside = which == b
        if inside.any():
            rows.append((float(edges[b]), float(edges[b + 1]), int(inside.sum()),
                         float(p[inside].mean()), float(y[inside].mean())))
    return rows


def expected_value(y, called):
    """Return `(value, calls)` of calling the clients marked True in `called`, in illustrative units.

    Each subscription among the called clients is worth `VALUE_PER_SUBSCRIPTION`, and each call costs `COST_PER_CALL`.
    The value is the total over the calls made, not an average.
    """
    y = np.asarray(y)
    called = np.asarray(called, dtype=bool)
    subscribed = int((y[called] == 1).sum())
    calls = int(called.sum())
    return VALUE_PER_SUBSCRIPTION * subscribed - COST_PER_CALL * calls, calls


def threshold_grid():
    """Return the thresholds 0.05 to 0.50 in steps of 0.01, ascending, as floats."""
    return np.round(np.arange(5, 51) / 100, 2)


def value_by_threshold(y, p, grid):
    """Return `(threshold, value, calls)` for each threshold in `grid`: call every client at or above the threshold."""
    p = np.asarray(p, dtype=float)
    rows = []
    for threshold in grid:
        value, calls = expected_value(y, p >= threshold)
        rows.append((float(threshold), value, calls))
    return rows


def best_threshold(rows):
    """Return the row of `value_by_threshold` with the highest value; a tie goes to the lower threshold."""
    best = rows[0]
    for row in rows[1:]:
        if row[1] > best[1]:
            best = row
    return best


def top_share(y, p, share=settings.BUDGET):
    """Return `(calls, found, value)` for the top `share` of calls by probability, ties broken by row order.

    `found` is the number of subscriptions among the calls made. The budget is `budget_size(len(y), share)` calls.
    """
    y = np.asarray(y)
    n = budget_size(len(y), share)
    order = np.argsort(-np.asarray(p, dtype=float), kind="stable")[:n]
    called = np.zeros(len(y), dtype=bool)
    called[order] = True
    value, calls = expected_value(y, called)
    return calls, int(y[order].sum()), value


def calibrate(fitted, X, y, method):
    """Return a calibrator of `method` ("sigmoid", "isotonic" or "temperature") fitted on `X` and `y`.

    `fitted` is an already fitted model. It is wrapped in `FrozenEstimator`, so only the calibrator's parameters are
    learned here: the model itself is not refitted. `X` and `y` must be calls the model did not train on.
    """
    return CalibratedClassifierCV(FrozenEstimator(fitted), method=method).fit(X, y)


def balanced_logistic():
    """Return the chapter-5 logistic pipeline with `class_weight="balanced"` on its logistic regression."""
    pipeline = onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA, spline_column="age")
    return pipeline.set_params(logistic__class_weight="balanced")


def smote_pipeline(sampling_strategy=0.5):
    """Return an unfitted imbalanced-learn pipeline: SMOTENC on ordinal codes, then the chapter-5 logistic pipeline.

    The input is one whole-number code per categorical column (`lib.features.ordinal_codes`), after the numeric
    columns, in the order of `NUMERIC` then `CATEGORICAL`. SMOTENC adds synthetic subscribers to the training rows only
    (imbalanced-learn resamples in `fit` and passes validation rows through unchanged). The frame step gives the
    columns their names back for the one-hot pipeline, which then scales and one-hot encodes as in chapter 5.
    """
    names = list(NUMERIC) + list(CATEGORICAL)
    categorical_positions = list(range(len(NUMERIC), len(names)))

    def with_names(values):
        return pd.DataFrame(np.asarray(values), columns=names)

    return ResamplingPipeline([
        ("resample", SMOTENC(categorical_features=categorical_positions, sampling_strategy=sampling_strategy,
                             random_state=settings.SEED)),
        ("frame", FunctionTransformer(with_names)),
        ("model", onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA, spline_column="age")),
    ])


def value_per_call(y_true, y_pred):
    """Return the value per call of calling the clients predicted positive, in illustrative units (a scorer)."""
    return expected_value(y_true, np.asarray(y_pred) == 1)[0] / len(y_true)


def choose_calibrator(y, candidates):
    """Return `(ranked, chosen, tie_check)` by the book's choice rule, for `candidates`: a dict of name to predicted
    probabilities.

    The candidates are sorted by Brier score, lowest first. Walking down the list, a candidate whose paired Brier
    difference to the next lowest is not established ties with it, so the tied group continues; the simplest member of
    the group is chosen (uncalibrated first, then `CALIBRATION_METHODS` in order). `tie_check` is the first comparison
    the walk makes, the lowest against the next lowest, as `(lower, higher, difference, low, high)`.
    """
    from lib.intervals import established, paired_interval
    from lib.metrics import brier_by_hand
    y = np.asarray(y)
    ranked = sorted(candidates, key=lambda name: brier_by_hand(y, candidates[name]))
    group = [ranked[0]]
    tie_check = None
    for previous, current in zip(ranked, ranked[1:]):
        difference, low, high = paired_interval(y, candidates[previous], candidates[current], brier_by_hand)
        if tie_check is None:
            tie_check = (previous, current, difference, low, high)
        if established(low, high):
            break
        group.append(current)
    rank = {"uncalibrated": -1, **{m: i for i, m in enumerate(CALIBRATION_METHODS)}}
    return ranked, min(group, key=lambda name: rank[name]), tie_check


def save_reliability(candidates, y, name):
    """Save the figure `name`: reliability curves before calibration (left) and after, for each calibrator (right)."""
    from lib.figures import ACCENT, INK, MUTED, new_figure, save
    fig, (left, right) = new_figure(columns=2, sharex=False)
    for ax, names, title in ((left, ["uncalibrated"], "before calibration"),
                             (right, list(CALIBRATION_METHODS), "after calibration")):
        ax.plot([0, 0.7], [0, 0.7], color=MUTED, linewidth=0.8, linestyle=":")
        for label, colour in zip(names, (INK, ACCENT, MUTED)):
            bins = bins_by_hand(candidates[label], y)
            ax.plot([row[3] for row in bins], [row[4] for row in bins], "o-", color=colour, label=label)
        ax.set_title(title)
        ax.set_xlabel("mean predicted probability in the bin")
        ax.legend(frameon=False)
    left.set_ylabel("observed rate in the bin")
    save(fig, name)


def within_month_before_after(y, before, after, month):
    """Return the within-month ROC AUC of `before` and `after` with intervals, and their paired difference.

    The result is `(line_before, line_after, line_difference)`, each a printable string for `report.show`.
    """
    from lib import report
    from lib.intervals import established, within_month_interval, within_month_paired
    from lib.metrics import roc_auc_by_hand, within_month
    lines = []
    for p in (before, after):
        value = within_month(y, p, month, roc_auc_by_hand)
        low, high = within_month_interval(y, p, month, roc_auc_by_hand)
        lines.append(f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)})")
    difference, low, high = within_month_paired(y, after, before, month, roc_auc_by_hand)
    verdict = "established" if established(low, high) else "no difference that this data can show"
    lines.append(f"{difference:.3f} (95% interval {low:.3f} to {high:.3f}; {verdict})")
    return tuple(lines)


def fitted_tuner(X, y, grid, cv=None):
    """Return a `TunedThresholdClassifierCV` fitted on `X` and `y` for the chapter-5 logistic regression, by value per call.

    `cv=None` uses the tuner's default folds, which are stratified and not shuffled; pass a splitter to choose the folds.
    The tuner picks the threshold from its folds, then refits the model on all of `X` and `y`.
    """
    from sklearn.metrics import make_scorer
    from sklearn.model_selection import TunedThresholdClassifierCV
    options = {} if cv is None else {"cv": cv}
    tuner = TunedThresholdClassifierCV(make_final_logistic(), scoring=make_scorer(value_per_call), thresholds=grid,
                                       random_state=settings.SEED, **options)
    return tuner.fit(X, y)


def tuned_threshold(X, y, grid, cv=None):
    """Return the threshold that `fitted_tuner` picks on `X` and `y`."""
    return fitted_tuner(X, y, grid, cv).best_threshold_


def threshold_rows(X, y, months):
    """Return the rows the threshold example prints, as (label, text) pairs, one value per row.

    The May probabilities are the forward fold for May: the chapter-5 logistic regression fitted on every call before
    2009-05 and scored on May, so no May call is in the model that scores it. The threshold tuner is fitted on the same
    calls before May, and its threshold is applied to May. A separate comparison fits the tuner on May's own calls by
    shuffled folds. Values are in illustrative units.
    """
    grid = threshold_grid()
    may = months == "2009-05"
    before_may = months < "2009-05"
    fwd_p = forward_scores(make_final_logistic, X, y, months)
    fwd_y, fwd_m = forward_rows(y, months)
    p_may, y_may, X_may = fwd_p[fwd_m == "2009-05"], fwd_y[fwd_m == "2009-05"], X[may]
    called = p_may >= BREAK_EVEN
    value, calls = expected_value(y_may, called)
    gap = (p_may >= 0.100) & (p_may < BREAK_EVEN)
    best = best_threshold(value_by_threshold(y_may, p_may, grid))
    tuner = fitted_tuner(X[before_may], y[before_may], grid)
    tuner_value, tuner_calls = expected_value(y_may, tuner.predict(X_may) == 1)
    explicit = tuned_threshold(X_may, y_may, grid, StratifiedKFold(5, shuffle=True, random_state=0))
    calls_top, found_top, value_top = top_share(y_may, p_may)
    forward_rows_mask = np.isin(months, FORWARD_MONTHS)
    best_forward = best_threshold(value_by_threshold(y[forward_rows_mask], fwd_p, grid))
    rows = [
        ("threshold tuner fitted on, calls before 2009-05", report.count(before_may.sum())),
        ("base rate, calls the tuner was fitted on", report.rate(y[before_may].mean())),
        ("May calls scored by the forward model", report.count(may.sum())),
        ("May calls between 0.100 and the value rule threshold", report.count(gap.sum())),
        ("value rule, threshold", report.rate(BREAK_EVEN)),
        ("value rule, value (illustrative units)", report.count(value)),
        ("value rule, calls", report.count(calls)),
        ("value rule calls, mean predicted probability", report.rate(p_may[called].mean())),
        ("value rule calls, observed subscription rate", report.rate(y_may[called].mean())),
        ("grid best in-sample on May, threshold", report.rate(best[0])),
        ("grid best in-sample on May, value (illustrative units)", report.count(best[1])),
        ("grid best in-sample on May, calls", report.count(best[2])),
        ("tuner fitted before May, threshold", report.rate(tuner.best_threshold_)),
        ("tuner fitted before May, value on May (illustrative units)", report.count(tuner_value)),
        ("tuner fitted before May, calls on May", report.count(tuner_calls)),
        ("tuner fitted on May's calls by shuffled folds, threshold", report.rate(explicit)),
    ]
    for month in FORWARD_MONTHS:
        share = (fwd_p[fwd_m == month] >= BREAK_EVEN).mean()
        rows.append((f"share of {month} calls called at the value rule threshold", report.rate(share)))
    rows += [
        ("top tenth of May, calls", report.count(calls_top)),
        ("top tenth of May, subscriptions found", report.count(found_top)),
        ("top tenth of May, value (illustrative units)", report.count(value_top)),
        ("forward grid best, threshold", report.rate(best_forward[0])),
        ("forward grid best, value (illustrative units)", report.count(best_forward[1])),
        ("forward grid best, calls", report.count(best_forward[2])),
        ("forward May probability, lowest", report.rate(p_may.min())),
        ("forward May probability, highest", report.rate(p_may.max())),
    ]
    return rows


def _candidates(base, X, y, fit, score):
    """Return each candidate's probabilities on the rows `score`: the uncalibrated model and each calibrator, which is
    fitted on the rows `fit`.
    """
    out = {"uncalibrated": base.predict_proba(X[score])[:, 1]}
    for method in CALIBRATION_METHODS:
        out[method] = calibrate(base, X[fit], y[fit], method).predict_proba(X[score])[:, 1]
    return out


def _candidate_rows(candidates, y, month):
    """Return the rows for each candidate's Brier score, log loss and mean prediction on `y`, with the paired Brier
    difference of each calibrator to the uncalibrated model, and the ranking by Brier score.
    """
    rows = []
    for name, p in candidates.items():
        rows.append((f"{name}, Brier score, {month}", report.score(brier_by_hand(y, p))))
        rows.append((f"{name}, log loss, {month}", report.score(log_loss_by_hand(y, p))))
        rows.append((f"{name}, mean predicted probability, {month}", report.rate(p.mean())))
        if name != "uncalibrated":
            difference, low, high = paired_interval(y, p, candidates["uncalibrated"], brier_by_hand)
            verdict = "established" if established(low, high) else "no difference that this data can show"
            rows.append((f"{name} minus uncalibrated, paired Brier difference, {month}",
                         f"{difference:.3f} (95% interval {low:.3f} to {high:.3f}; {verdict})"))
    ranked = sorted(candidates, key=lambda name: brier_by_hand(y, candidates[name]))
    rows.append((f"ranked by Brier score, {month}", " < ".join(ranked)))
    return rows


def compare_rows(X, y, months):
    """Return `(rows, candidates, y_report)`: the rows the calibrator example prints, the candidates' probabilities on the
    reported month, and that month's outcomes.

    The base model is fitted on the 2008 calls. The choice is made on May 2009: each calibrator is fitted on March and
    April, and the lowest Brier score on May is ranked by the choice rule (`choose_calibrator`). The chosen method is
    then fitted again on March to May and reported on June, a month the choice never saw. Probability scores are
    pooled over the calls of each month.
    """
    base_calls, choice_fit = months < "2009-01", np.isin(months, ["2009-03", "2009-04"])
    choice_on, report_fit = months == "2009-05", np.isin(months, ["2009-03", "2009-04", "2009-05"])
    report_on = months == "2009-06"
    base = make_final_logistic().fit(X[base_calls], y[base_calls])
    rows = [
        ("calls the base model trained on (2008)", report.count(base_calls.sum())),
        ("calls the choice calibrators were fitted on, 2009-03 and 2009-04", report.count(choice_fit.sum())),
        ("calls the choice was made on, 2009-05", report.count(choice_on.sum())),
        ("base rate, 2009-05", report.rate(y[choice_on].mean())),
        ("calls the reported calibrators were fitted on, 2009-03 to 2009-05", report.count(report_fit.sum())),
        ("calls reported, 2009-06", report.count(report_on.sum())),
        ("base rate, 2009-06", report.rate(y[report_on].mean())),
    ]
    may_candidates = _candidates(base, X, y, choice_fit, choice_on)
    rows += _candidate_rows(may_candidates, y[choice_on], "2009-05")
    ranked, chosen, (lower, higher, difference, low, high) = choose_calibrator(y[choice_on], may_candidates)
    verdict = "established" if established(low, high) else "no difference that this data can show"
    rows.append((f"{lower} minus {higher}, paired Brier difference, 2009-05",
                 f"{difference:.3f} (95% interval {low:.3f} to {high:.3f}; {verdict})"))
    rows.append(("chosen by the choice rule, on 2009-05", chosen))
    june_candidates = _candidates(base, X, y, report_fit, report_on)
    rows += _candidate_rows(june_candidates, y[report_on], "2009-06")
    rows.append(("chosen method, reported on 2009-06, Brier score", report.score(brier_by_hand(
        y[report_on], june_candidates[chosen]))))
    return rows, june_candidates, y[report_on]


def calibration_month_rows(base, calibrator, X, y, months, month_names):
    """Return, for each named month, the observed rate and the mean prediction before and after calibration.

    The calibrator is fitted on these months, so the after values are in-sample.
    """
    rows = []
    for month in month_names:
        mask = months == month
        rows.append((f"observed rate, {month}", report.rate(y[mask].mean())))
        rows.append((f"mean predicted before calibration, {month}",
                     report.rate(base.predict_proba(X[mask])[:, 1].mean())))
        rows.append((f"mean predicted after calibration, {month}",
                     report.rate(calibrator.predict_proba(X[mask])[:, 1].mean())))
    return rows


def isotonic_range_rows(base, calibrator, X_fit, X, y, months):
    """Return the rows that show where an isotonic calibrator's fitted range ends and what it does beyond it.

    The fitted range is the span of the base scores the calibrator was fitted on. Scores below it get the lowest step's
    value and scores above it the highest (`out_of_bounds="clip"`). The rows count the scored calls beyond the range,
    the value the calibrator gives below it, and the fitting calls that the lowest step rests on.
    """
    from sklearn.isotonic import IsotonicRegression
    iso = calibrator.calibrated_classifiers_[0].calibrators[0]
    if not isinstance(iso, IsotonicRegression):
        return []
    before = base.predict_proba(X)[:, 1]
    fit_before = base.predict_proba(X_fit)[:, 1]
    low = float(iso.predict([0.0])[0])
    at_low = np.isclose(calibrator.predict_proba(X)[:, 1], low)
    fit_at_low = np.isclose(iso.predict(fit_before), low)
    return [
        ("calibrator fitted range, base scores", f"{iso.X_min_:.3f} to {iso.X_max_:.3f}"),
        ("later calls below the fitted range", report.count((before < iso.X_min_).sum())),
        ("later calls above the fitted range", report.count((before > iso.X_max_).sum())),
        ("calibrated value below the fitted range", report.rate(low)),
        ("fitting calls at the lowest step", report.count(fit_at_low.sum())),
        ("later calls at the lowest step", report.count(at_low.sum())),
        ("later calls at the lowest step, subscribed share", report.rate(y[at_low].mean())),
        ("later calls, distinct base probabilities", report.count(len(np.unique(before)))),
        ("later calls, distinct calibrated probabilities", report.count(len(np.unique(
            calibrator.predict_proba(X)[:, 1])))),
    ]


def later_call_rows(base, calibrator, X, y, months, X_fit):
    """Return the rows for the later calls: the rates, the mean predictions, the Brier scores (pooled), the within-month
    ROC AUC before and after calibration with its paired difference, and the AUC after calibration with ties broken by
    the uncalibrated score. `X_fit` holds the calls the calibrator was fitted on, for the isotonic rows.
    """
    before = base.predict_proba(X)[:, 1]
    after = calibrator.predict_proba(X)[:, 1]
    before_line, after_line, difference_line = within_month_before_after(y, before, after, months)
    # Ties in the calibrated score are broken by the uncalibrated score: rank by (after, before), so no tie is left.
    tie_broken = np.empty(len(after))
    tie_broken[np.lexsort((before, after))] = np.arange(len(after))
    tied_line = report.score(within_month(y, tie_broken, months, roc_auc_by_hand))
    return [
        ("later calls, count", report.count(len(y))),
        ("later calls, base rate", report.rate(y.mean())),
        ("later calls, mean predicted before calibration", report.rate(before.mean())),
        ("later calls, mean predicted after calibration", report.rate(after.mean())),
        ("later calls, Brier score before calibration", report.score(brier_by_hand(y, before))),
        ("later calls, Brier score after calibration", report.score(brier_by_hand(y, after))),
        ("later calls, within-month ROC AUC, before calibration", before_line),
        ("later calls, within-month ROC AUC, after calibration", after_line),
        ("later calls, within-month ROC AUC, after minus before", difference_line),
        ("later calls, within-month ROC AUC, after with ties broken by before", tied_line),
    ] + isotonic_range_rows(base, calibrator, X_fit, X, y, months)
