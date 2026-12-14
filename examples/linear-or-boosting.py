"""Score the one-column rule, the final logistic regression and boosting on the same forward folds, and compare them.

The final logistic regression is the chapter's model: a one-hot logistic regression at the penalty `alpha-path` chose,
with `pdays` as a number (the treatment `sentinel-as-missing` found better) and `age` as a spline (the treatment
`age-spline` found better). The one-column rule scores each `poutcome` level by its training subscribed rate, and
boosting is `make_hgb()` on the 19 honest columns. Every score is within each forward month and averaged, with an
interval; the paired difference shows whether a linear model is enough here.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib.baselines import one_column_rule
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import onehot_scaled_pipeline, ordinal_codes
from lib.linear import FINAL_ALPHA, forward_scores, print_difference, print_score
from lib.models import make_hgb
from lib.splits import forward_predictions

SPLINE_COLUMN = "age"  # `age-spline`: the spline beat `age` as one column
RULE_COLUMN = "poutcome"  # the categorical column the one-column rule reads, as chapter 2 chose it

HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()


def rule_fit_predict(X_train, y_train, X_valid):
    """Score each validation call by the training subscribed rate of its `poutcome` level (chapter 2's rule)."""
    return one_column_rule(X_train.assign(**{TARGET: y_train}), X_valid, RULE_COLUMN)


rule = forward_predictions(rule_fit_predict, dev[HONEST], y, months)
logistic = forward_scores(
    lambda: onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA, spline_column=SPLINE_COLUMN), dev[HONEST], y, months)
boosting = forward_scores(make_hgb, dev[HONEST], y, months)
# The same boosting on ordinal codes, the coding `encodings-for-each-model` chose for boosting.
codes = dev[list(NUMERIC)].join(ordinal_codes(dev, CATEGORICAL))
boosting_ordinal = forward_scores(make_hgb, codes, y, months)

print_score("one-column rule (poutcome), within-month forward ROC AUC", y, months, rule)
print_score("final logistic regression, within-month forward ROC AUC", y, months, logistic)
print_score("boosting, make_hgb(), within-month forward ROC AUC", y, months, boosting)
print_score("boosting, make_hgb() on ordinal codes, within-month forward ROC AUC", y, months, boosting_ordinal)
print_difference("difference, logistic regression minus boosting", y, months, logistic, boosting)
print_difference("difference, logistic regression minus boosting on ordinal codes", y, months, logistic,
                 boosting_ordinal)
