"""Compare two ways of reading `pdays`, in the same logistic regression, on the forward folds.

As a number, 999 stays in the column and the model reads it as a very large number of days. As a missing value with an
indicator, 999 becomes missing, a flag column `pdays_was_999` marks the calls that had it, and the median of the
training calls fills the gap inside each fold. Both fits use the same penalty and the same other columns, so the paired
interval compares only how `pdays` is read. Scores are within each forward month and averaged.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import onehot_scaled_pipeline, sentinel_as_missing
from lib.linear import FINAL_ALPHA, forward_scores, print_difference, print_score

SENTINEL_FLAG = "pdays_was_999"

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()

treated = sentinel_as_missing(dev)
report.show("calls with pdays missing after the change", report.count(int(treated["pdays"].isna().sum())))

number_scores = forward_scores(
    lambda: onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA), dev[list(NUMERIC) + list(CATEGORICAL)], y, months)
missing_scores = forward_scores(
    lambda: onehot_scaled_pipeline(list(NUMERIC) + [SENTINEL_FLAG], CATEGORICAL, FINAL_ALPHA),
    treated[list(NUMERIC) + [SENTINEL_FLAG] + list(CATEGORICAL)], y, months)

print_score("logistic regression, pdays as a number, within-month forward ROC AUC", y, months, number_scores)
print_score("logistic regression, pdays missing with indicator, within-month forward ROC AUC", y, months, missing_scores)
print_difference("difference, as a number minus missing with indicator", y, months, number_scores, missing_scores)
