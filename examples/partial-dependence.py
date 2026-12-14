"""Average and individual partial dependence of age and campaign for both models, fitted on all development calls.

The averages move `age` or `campaign` on every development call and average the predictions. The individual curves
move `age` on the first three calls of the forward folds. The log-odds gap between two calls at each grid point shows
whether their curves are parallel on the log-odds scale. Partial dependence uses scikit-learn's brute method for both
models, which averages the predictions directly: with the default method, the boosting model's curve came out flat
across age, as the shared pipeline orders this model's columns.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np
from sklearn.inspection import partial_dependence

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.linear import make_final_logistic
from lib.models import make_hgb
from lib.splits import FORWARD_MONTHS

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
features = NUMERIC + CATEGORICAL
X = dev[features].copy()
X["age"] = X["age"].astype(float)
X["campaign"] = X["campaign"].astype(float)
y = dev[TARGET].to_numpy()
months = dev["call_month"].astype(str).to_numpy()
first_three = np.flatnonzero(np.isin(months, FORWARD_MONTHS))[:3]


def log_odds(p):
    """Return the log odds of probabilities `p`."""
    return np.log(p / (1 - p))


for label, make_model in [("carried logistic regression", make_final_logistic),
                          ("HistGradientBoostingClassifier", make_hgb)]:
    model = make_model().fit(X, y)
    for feature in ["age", "campaign"]:
        result = partial_dependence(model, X, features=[feature], kind="average", grid_resolution=5, method="brute")
        grid = result["grid_values"][0]
        average = result["average"][0]
        report.show(f"{label}, average prediction by {feature}",
                    "; ".join(f"{g:.1f}: {report.rate(a)}" for g, a in zip(grid, average)))
    result = partial_dependence(model, X, features=["age"], kind="individual", grid_resolution=5, method="brute")
    grid = result["grid_values"][0]
    curves = log_odds(result["individual"][0][first_three])
    report.show(f"{label}, age grid", ", ".join(f"{g:.1f}" for g in grid))
    for row, curve in zip(first_three[1:], curves[1:]):
        report.show(f"{label}, row {row} minus row {first_three[0]}, log odds at each age",
                    ", ".join(f"{d:.3f}" for d in curve - curves[0]))
