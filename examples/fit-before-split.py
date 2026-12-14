"""Measure what fitting preparation on all development rows, before the folds, adds to a forward or random score.

Two preparations are fitted both ways: the per-level mean of the label over `job|education` (a target encoding), which
feeds `make_hgb()` as one column, and a median imputer and a scaler, which feed a logistic regression. Each gap is the
score with the preparation fitted on all development rows minus the score with it fitted inside each fold, on the same
rows, with a paired 95% interval. The forward score is the within-month ROC AUC on the forward folds (9,249 calls), with
the paired within-month interval; the random-fold score is the pooled out-of-fold ROC AUC over the 36,939 development
calls, with the paired interval over those calls.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np

from lib.data import MONTH, TARGET, development_mask, load_calls
from lib.leaks import preparation_comparisons, preparation_gaps
from lib.report import show
from lib.splits import FORWARD_MONTHS, forward_months

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()
forward_y = y[np.isin(months, FORWARD_MONTHS)]
forward_month = forward_months(months)

# Each preparation is fitted on all development rows (the first version) and inside each fold (the second).
for name, X_all, fit_all, X_inside, fit_inside in preparation_comparisons(dev, y):
    for label, text in preparation_gaps(name, X_all, fit_all, X_inside, fit_inside, y, months, forward_y, forward_month):
        show(label, text)
