"""Fit three boosting libraries on the same forward folds, with the same columns, rounds, learning rate and leaves, and
compare them.

The libraries are scikit-learn's HistGradientBoostingClassifier, LightGBM and XGBoost. Each reads the `category`
columns as categories, so the same columns are used and each library handles them its own way. Every library gets 100
rounds at a learning rate of 0.1 and at most 31 leaves. Beyond those, each keeps settings of its own: scikit-learn's
model and LightGBM add no penalty and need at least 20 calls per leaf; XGBoost keeps its default penalty of 1, sets its
leaf minimum as a sum of curvatures rather than a count of calls, and reads each column in 256 bins rather than 255.
Every score is the within-month forward score: ROC AUC and average precision, with intervals; the paired differences
are read the same way, on `settings.BOOTSTRAP` resamples. The one-column rule of chapter 2 (the training subscribed rate
of each `poutcome` level) is scored on the same folds, with no fit.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np

from lib import report
from lib.baselines import one_column_rule
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.metrics import average_precision_by_hand, roc_auc_by_hand
from lib.splits import forward_predictions
from lib.trees import LIBRARIES, library_scores, month_roc_lines, within_difference_lines, within_score_line

N = settings.BOOTSTRAP
HONEST = list(NUMERIC) + list(CATEGORICAL)

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
scores = library_scores(dev, y, months)


def rule_fit_predict(X_train, y_train, X_valid):
    """Score each validation call by the training subscribed rate of its `poutcome` level."""
    return one_column_rule(X_train.assign(**{TARGET: y_train}), X_valid, "poutcome")


rule = forward_predictions(rule_fit_predict, dev[HONEST], y, months)

report.show("bootstrap resamples per interval", report.count(N))
for name in LIBRARIES:
    within_score_line(f"{name}, within-month ROC AUC on the forward folds", y, months, scores[name], roc_auc_by_hand,
                      n=N)
    within_score_line(f"{name}, within-month average precision on the forward folds", y, months, scores[name],
                      average_precision_by_hand, n=N)
    month_roc_lines(name, y, months, scores[name])
within_score_line("one-column rule (poutcome), within-month ROC AUC on the forward folds", y, months, rule,
                  roc_auc_by_hand, n=N)
month_roc_lines("one-column rule (poutcome)", y, months, rule)

HGB, LGBM, XGB = LIBRARIES
within_difference_lines(y, months, {**scores, "rule": rule}, [
    (f"difference, {HGB} minus {LGBM}", HGB, LGBM),
    (f"difference, {HGB} minus {XGB}", HGB, XGB),
    (f"difference, {LGBM} minus {XGB}", LGBM, XGB),
    (f"difference, {HGB} minus the one-column rule", HGB, "rule"),
], roc_auc_by_hand, n=N)

rounded = [np.round(scores[name], 3) for name in LIBRARIES]
agree = int(np.sum((rounded[0] == rounded[1]) & (rounded[1] == rounded[2])))
report.show("calls whose three library probabilities agree at 3 dp", report.count(agree))
