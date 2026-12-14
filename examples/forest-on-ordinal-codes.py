"""Fit a random forest on the forward folds with the categories as ordinal codes, and read it against the logistic regression.

The forest has 100 trees, leaves of 20 calls, `sqrt` features and one job, fixed so that its output repeats. It reads
each categorical column as a number (the code of its level), the encoding chapter 5 found better for boosting. Every
score is the within-month ROC AUC on the forward folds, with its interval; the paired difference is the final logistic
regression minus the forest, each fitted on the same training folds.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)

from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.linear import forward_scores, make_final_logistic
from lib.metrics import roc_auc_by_hand
from lib.trees import make_forest, tree_columns, within_difference_line, within_score_line

HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()

forest = forward_scores(make_forest, tree_columns(dev), y, months)
logistic = forward_scores(make_final_logistic, dev[HONEST], y, months)

within_score_line("random forest, within-month ROC AUC on the forward folds", y, months, forest, roc_auc_by_hand)
within_score_line("final logistic regression, within-month ROC AUC on the forward folds", y, months, logistic,
                  roc_auc_by_hand)
within_difference_line("difference, logistic regression minus forest", y, months, logistic, forest, roc_auc_by_hand)
