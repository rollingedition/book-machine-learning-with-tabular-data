"""Measure how much the call's `duration` adds to the forward score, and to the score on random folds.

The model is `make_hgb()` on the 19 honest features, with and without `duration`. `duration` is known only after the
call ends, so it is a leak. The forward score is the within-month ROC AUC on the forward folds (9,249 calls): each
validation month is scored alone and the months are averaged with weights equal to their calls. The pooled forward ROC
AUC is printed beside it, labelled as pooled, because it is not the forward score. The random-fold score is the pooled
out-of-fold ROC AUC over the 36,939 development calls. Each score has its 95% interval over its own calls.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np
from sklearn.metrics import roc_auc_score

from lib.data import CATEGORICAL, DURATION, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.intervals import within_month_interval
from lib.leaks import TOO_GOOD_FLAG, auc_interval
from lib.metrics import roc_auc_by_hand, within_month
from lib.report import count, score, show
from lib.splits import FORWARD_MONTHS, fit_hgb, forward_months, forward_predictions, fold_scores, random_folds

HONEST = NUMERIC + CATEGORICAL  # the 19 features known before the call
WITH_DURATION = HONEST + [DURATION]

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()
forward_rows = np.isin(months, FORWARD_MONTHS)  # the calls the forward folds score, in file order
forward_y = y[forward_rows]
forward_month = forward_months(months)  # the validation month of each of those calls

show("development calls", count(len(y)))
show("forward calls", count(len(forward_y)))
show("too-good bar for a forward score", score(TOO_GOOD_FLAG))  # the module's alarm for a whole model's forward score; no column check reads it

for label, cols in (("honest 19", HONEST), ("honest 19 plus duration", WITH_DURATION)):
    X = dev[cols]

    # Random folds: every development call is scored once, by a model that did not see it.
    _, random_pooled = fold_scores(fit_hgb, X, y, random_folds(y))
    random_auc = roc_auc_score(y, random_pooled)
    low, high = auc_interval(y, random_pooled)
    show(f"random folds, {label}, pooled ROC AUC", score(random_auc))
    show(f"random folds, {label}, interval", f"{score(low)} to {score(high)}")

    # Forward folds: each call from March to June 2009 is scored by a model trained on earlier months only.
    pooled = forward_predictions(fit_hgb, X, y, months)
    show(f"forward folds, {label}, pooled ROC AUC, not the forward score", score(roc_auc_score(forward_y, pooled)))
    forward_auc = within_month(forward_y, pooled, forward_month, roc_auc_by_hand)
    low, high = within_month_interval(forward_y, pooled, forward_month, roc_auc_by_hand)
    show(f"forward folds, {label}, within-month ROC AUC", score(forward_auc))
    show(f"forward folds, {label}, within-month interval", f"{score(low)} to {score(high)}")
    assert forward_auc < TOO_GOOD_FLAG  # the prose relies on it: neither forward score reaches the bar
