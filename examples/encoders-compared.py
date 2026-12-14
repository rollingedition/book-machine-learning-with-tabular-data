"""Compare two ways of coding the categorical columns, for a logistic regression and for boosting, on the forward folds.

The logistic regression reads a one-hot column per level; the boosting model reads a category as it is (`make_hgb`
with `category` columns) or as one whole number per level (ordinal codes). Each model is scored on the forward calls,
within each month and averaged, with an interval, and the two codings of each model are compared on the same
resampled calls. The penalty of the logistic regression is the one `alpha-path` chose.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np
from sklearn.preprocessing import OneHotEncoder

from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import onehot_by_hand, onehot_scaled_pipeline, ordinal_codes
from lib.linear import FINAL_ALPHA, forward_scores, print_difference, print_score
from lib.models import make_hgb


df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()

# One-hot columns written out in numpy, checked against scikit-learn's encoder on the job column.
levels = list(dev["job"].cat.categories)
encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(dev[["job"]])
assert np.array_equal(onehot_by_hand(dev["job"], levels), encoder.transform(dev[["job"]])), "one-hot codes differ"

codes = dev[NUMERIC].join(ordinal_codes(dev, CATEGORICAL))
features = list(NUMERIC) + list(CATEGORICAL)

logistic_onehot = forward_scores(lambda: onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA), dev[features], y, months)
logistic_ordinal = forward_scores(lambda: onehot_scaled_pipeline(list(codes.columns), [], FINAL_ALPHA), codes, y, months)
boost_native = forward_scores(make_hgb, dev[features], y, months)
boost_ordinal = forward_scores(make_hgb, codes, y, months)

print_score("logistic regression, one-hot columns, within-month forward ROC AUC", y, months, logistic_onehot)
print_score("logistic regression, ordinal codes, within-month forward ROC AUC", y, months, logistic_ordinal)
print_score("boosting, category columns, within-month forward ROC AUC", y, months, boost_native)
print_score("boosting, ordinal codes, within-month forward ROC AUC", y, months, boost_ordinal)
print_difference("difference, logistic one-hot minus logistic ordinal", y, months, logistic_onehot, logistic_ordinal)
print_difference("difference, boosting category minus boosting ordinal", y, months, boost_native, boost_ordinal)
