"""Fit CatBoost on the forward folds with its categories as strings, and show where its scores come from.

The model is CatBoost with symmetric trees of depth 4, for 100 rounds, the categories given as strings. Each validation
month is one fold, so each fold's ROC AUC is that month's own score. The within-month score is the book's forward score,
with its interval. The pooled ROC AUC is printed too, labelled as pooled: it mixes the months' levels with their ranking.
The calendar column `month` is one of the categories, and for each validation month the calls whose `month` value never
occurs in that fold's training calls are counted.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and CatBoost)

from lib import report
from lib.data import CATEGORICAL, TARGET, development_mask, load_calls
from lib.intervals import bootstrap_interval
from lib.linear import forward_rows
from lib.metrics import roc_auc_by_hand
from lib.splits import FORWARD_MONTHS, forward_folds, forward_predictions
from lib.trees import RESAMPLES, make_catboost, strings_for_catboost, within_score_line

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
X = strings_for_catboost(dev)
y = dev[TARGET].to_numpy()
months = dev["call_month"].to_numpy()
cat_features = sorted(CATEGORICAL)


def catboost_fit_predict(X_train, y_train, X_valid):
    """Fit a fresh CatBoost on the training rows, with the categories named, and return the subscription probabilities."""
    model = make_catboost(iterations=100, depth=4)
    model.fit(X_train, y_train, cat_features=cat_features)
    return model.predict_proba(X_valid)[:, 1]


pooled = forward_predictions(catboost_fit_predict, X, y, months)
y_fwd, month_fwd = forward_rows(y, months)

for month in FORWARD_MONTHS:
    rows = month_fwd == month
    report.show(f"CatBoost, ROC AUC on {month} alone", report.score(roc_auc_by_hand(y_fwd[rows], pooled[rows])))

within_score_line("CatBoost, within-month ROC AUC on the forward folds", y, months, pooled, roc_auc_by_hand)

pooled_value = roc_auc_by_hand(y_fwd, pooled)
low, high = bootstrap_interval(y_fwd, pooled, roc_auc_by_hand, n=RESAMPLES)
report.show("CatBoost, pooled ROC AUC (pooled, not the forward score)",
            f"{report.score(pooled_value)} (95% interval {report.score(low)} to {report.score(high)}; "
            f"{report.count(len(y_fwd))} calls)")

for train_index, valid_index in forward_folds(months, FORWARD_MONTHS):
    valid_month = months[valid_index[0]]
    seen = set(X["month"].iloc[train_index])
    unseen = int(sum(value not in seen for value in X["month"].iloc[valid_index]))
    report.show(f"calls in {valid_month} whose month never occurs in the training calls",
                f"{report.count(unseen)} of {report.count(len(valid_index))}")
