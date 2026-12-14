"""Fit each library twice on the same fold and check that the two probability arrays are identical.

The fold trains on the calls before June 2009 and predicts June 2009. Each of the four libraries is fitted twice in
this process with the settings the book fixes: two threads, the seed and, for LightGBM, the determinism options. The
check shows what one process can show. It does not show that the same bits come out on another machine or at another
thread count; the book states that separately.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and the libraries)
import numpy as np

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, load_calls
from lib.models import make_hgb
from lib.trees import make_catboost, make_lightgbm, make_xgboost, strings_for_catboost

HONEST = list(NUMERIC) + list(CATEGORICAL)

df = load_calls()
train = df[df["call_month"] < "2009-06"]
valid = df[df["call_month"] == "2009-06"]
y_train = train[TARGET].to_numpy()
report.show("training calls", report.count(len(train)))
report.show("validation calls (June 2009)", report.count(len(valid)))


def fit_twice(make_model, X_train, X_valid, **fit_options):
    """Return the two probability arrays of two fresh fits of `make_model` on the same training rows."""
    first = make_model().fit(X_train, y_train, **fit_options).predict_proba(X_valid)[:, 1]
    second = make_model().fit(X_train, y_train, **fit_options).predict_proba(X_valid)[:, 1]
    return first, second


libraries = [
    ("HistGradientBoostingClassifier", make_hgb, HONEST, {}),
    ("LightGBM", make_lightgbm, HONEST, {}),
    ("XGBoost", make_xgboost, HONEST, {}),
    ("CatBoost, 100 rounds, depth 4", lambda: make_catboost(iterations=100, depth=4), None,
     {"cat_features": sorted(CATEGORICAL)}),
]
for name, make_model, columns, options in libraries:
    if columns is None:
        X_train = strings_for_catboost(train)
        X_valid = strings_for_catboost(valid)
    else:
        X_train = train[columns]
        X_valid = valid[columns]
    first, second = fit_twice(make_model, X_train, X_valid, **options)
    report.show(f"{name}, two fits give identical probabilities", "yes" if np.array_equal(first, second) else "no")
