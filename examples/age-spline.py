"""Compare the logistic regression with `age` as one scaled column against `age` as a cubic spline, on the forward folds.

A straight line in `age` gives the same change in log odds for every year of age. A spline bends: each of its basis
columns is a weight that rises and falls over the range of `age`, and the logistic regression learns one coefficient
for each. The example prints how many columns the spline makes from `age`, the two within-month forward scores with
intervals, and the paired difference. Both models use the same penalty and the same other columns.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from sklearn.preprocessing import SplineTransformer

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import SPLINE_KNOTS, onehot_scaled_pipeline
from lib.linear import FINAL_ALPHA, forward_scores, print_difference, print_score


df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()

# The number of spline columns: n_knots + degree - 2 with include_bias=False (TB-19), so 6 at five knots and degree 3.
spline = SplineTransformer(n_knots=SPLINE_KNOTS, degree=3, knots="quantile", include_bias=False).fit(dev[["age"]])
report.show("spline knots", str(SPLINE_KNOTS))
report.show("columns the spline makes from age", str(spline.n_features_out_))

features = dev[list(NUMERIC) + list(CATEGORICAL)]
straight = forward_scores(lambda: onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA), features, y, months)
bent = forward_scores(
    lambda: onehot_scaled_pipeline(NUMERIC, CATEGORICAL, FINAL_ALPHA, spline_column="age"), features, y, months)

print_score("logistic regression, age as one column, within-month forward ROC AUC", y, months, straight)
print_score("logistic regression, age as a spline, within-month forward ROC AUC", y, months, bent)
print_difference("difference, one column minus spline", y, months, straight, bent)
