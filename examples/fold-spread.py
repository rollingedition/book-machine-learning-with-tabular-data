"""Print each forward fold's ROC AUC with its count and interval, then the pooled and within-month scores of all four.

The model is `make_hgb()` on the 19 honest features, trained for each fold on the development calls of earlier months
(`forward_predictions`). The folds validate March, April, May and June 2009, with 282, 2,458, 5,794 and 715 calls. A
fold is one month, so its ROC AUC is that month's within-month score. The within-month ROC AUC of the forward calls
averages the folds with weights equal to their calls. The pooled ROC AUC scores all the calls at once, so it also
counts how the months' levels differ. The month-average reference gives each call its month's mean prediction: it ranks
no call within its month, yet its pooled score is above the model's pooled score.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np
from sklearn.metrics import roc_auc_score

from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.intervals import bootstrap_interval
from lib.report import count, score, show
from lib.schemes import reference_lines, within_month_lines
from lib.splits import FORWARD_MONTHS, fit_hgb, forward_predictions

FEATURES = NUMERIC + CATEGORICAL  # the 19 honest features

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
X = dev[FEATURES]
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()

# The pooled forward predictions, in row order: each call from March to June 2009 scored by the fold for its month.
forward_rows = np.isin(months, FORWARD_MONTHS)
pooled = forward_predictions(fit_hgb, X, y, months)
forward_y = y[forward_rows]
forward_months = months[forward_rows]

fold_aucs = []
for number, month in enumerate(FORWARD_MONTHS, start=1):
    rows = forward_months == month
    fold_y = forward_y[rows]
    fold_score = pooled[rows]
    auc = roc_auc_score(fold_y, fold_score)
    fold_aucs.append(auc)
    low, high = bootstrap_interval(fold_y, fold_score, roc_auc_score)
    show(f"fold {number} month", month)
    show(f"fold {number} calls", count(int(rows.sum())))
    # Each month's own base rate: pooling the four folds mixes months whose rates differ.
    show(f"fold {number} base rate", score(fold_y.mean()))
    show(f"fold {number} ROC AUC", score(auc))
    show(f"fold {number} interval", f"{score(low)} to {score(high)}")
    show(f"fold {number} interval width", score(high - low))

# Highest minus lowest, from the unrounded fold scores.
show("spread", score(max(fold_aucs) - min(fold_aucs)))

# All forward calls: the pooled score, the within-month score with its interval, and the month-average reference.
show("forward calls", count(len(forward_y)))
show("forward pooled ROC AUC", score(roc_auc_score(forward_y, pooled)))
for label, text in within_month_lines("forward", forward_y, pooled, forward_months) + reference_lines(
    forward_y, pooled, forward_months
):
    show(label, text)
