"""Explaining a fitted model: permutation importance by hand, the scikit-learn check, and the glass-box model.

`permutation_by_hand` shuffles one column at a time and reports how far the ROC AUC falls. It draws its shuffles the
way scikit-learn's `permutation_importance` does, so the two agree to three decimals on the same calls. Given `month`,
it shuffles inside each month only, so a call keeps the economic values of its own month. `ranked` and
`competition_ranks` order the drops, `constant_within_month` says which columns cannot rank calls inside a month, and
`sklearn_permutation` gives the scikit-learn values to compare against. `make_ebm` returns the interpret library's
glass-box classifier with the book's settings, `fit_ebm` fits it on a fold, and `ebm_terms` lists its largest terms.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.inspection import permutation_importance

from lib import SEED, report
from lib.leaks import within_month_auc_interval
from lib.metrics import roc_auc_by_hand, within_month


def _roc(y, score, month):
    """Return the ROC AUC of `score`, or the within-month ROC AUC when `month` is given."""
    if month is None:
        return roc_auc_by_hand(y, score)
    return within_month(y, score, month, roc_auc_by_hand)


def _blocks(n, month):
    """Return the row positions each shuffle stays inside: all rows, or one block per month in sorted order."""
    if month is None:
        return [np.arange(n)]
    month = np.asarray(month)
    return [np.flatnonzero(month == label) for label in sorted(set(month.tolist()))]


def permutation_by_hand(score_fn, X, y, cols, n_repeats=5, seed=SEED, month=None):
    """Return `{column: mean drop in ROC AUC}` when each column of `cols` is shuffled, `n_repeats` times.

    `score_fn(X)` returns one score per row of `X` (a fitted model's probability of the second class). The drop is the
    unshuffled score minus the shuffled one, averaged over the repeats. The draws follow scikit-learn: one seed is drawn
    from `RandomState(seed)`, every column starts a fresh `RandomState` from that seed, and each repeat shuffles the
    already shuffled order. With `month` (one label per row), each shuffle stays inside its month, and the score is the
    within-month ROC AUC; otherwise it is the ROC AUC of all rows.
    """
    y = np.asarray(y)
    n = len(X)
    blocks = _blocks(n, month)
    base = _roc(y, score_fn(X), month)
    column_seed = np.random.RandomState(seed).randint(np.iinfo(np.int32).max + 1)
    drops = {}
    for column in cols:
        generator = np.random.RandomState(column_seed)
        orders = [block.copy() for block in blocks]
        values = X[column].array
        drop_values = []
        for _ in range(n_repeats):
            full = np.arange(n)
            for block, order in zip(blocks, orders):
                generator.shuffle(order)
                full[block] = order
            values = values[full]  # each repeat reorders the column as already shuffled, as scikit-learn does
            shuffled = X.copy()
            shuffled[column] = values
            drop_values.append(base - _roc(y, score_fn(shuffled), month))
        drops[column] = float(np.mean(drop_values))
    return drops


def sklearn_permutation(model, X, y, n_repeats=5, seed=SEED):
    """Return `{column: mean drop}` from scikit-learn's `permutation_importance` (ROC AUC, same repeats and seed)."""
    result = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=n_repeats, random_state=seed)
    return {column: float(result.importances_mean[i]) for i, column in enumerate(X.columns)}


def ranked(values, k=None):
    """Return `(name, value)` pairs sorted from the largest value down; ties keep the order of the dictionary."""
    pairs = sorted(values.items(), key=lambda pair: -pair[1])
    return pairs if k is None else pairs[:k]


def competition_ranks(values):
    """Return `{name: rank}` with rank 1 for the largest value; tied values share the rank of the first of them."""
    return {name: 1 + sum(other > value for other in values.values()) for name, value in values.items()}


def constant_within_month(df, cols, month_column):
    """Return the names in `cols` that take one value in every month of `df`, sorted by name."""
    constant = []
    for column in cols:
        counts = df.groupby(month_column, observed=True)[column].nunique(dropna=False)
        if (counts <= 1).all():
            constant.append(column)
    return sorted(constant)


def make_ebm(**overrides):
    """Return an unfitted interpret `ExplainableBoostingClassifier` with the book's settings.

    The random state is `SEED`, the threads are `settings.THREADS`, pairs are limited to `interactions=3` and one outer
    bag, which keeps a four-fold run within the example's time at two threads. Keyword arguments replace any of them.
    """
    params = {"random_state": SEED, "n_jobs": settings.THREADS, "interactions": 3, "outer_bags": 1}
    params.update(overrides)
    return ExplainableBoostingClassifier(**params)


def fit_ebm(X_train, y_train, X_valid):
    """Fit a fresh `make_ebm()` on the training rows and return the subscription probability of each validation row."""
    model = make_ebm()
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1]


def ebm_terms(model, k=None):
    """Return `(term name, importance)` of a fitted EBM, largest importance first; ties sorted by name."""
    data = model.explain_global().data()
    pairs = list(zip(data["names"], data["scores"]))
    pairs.sort(key=lambda pair: (-float(pair[1]), str(pair[0])))
    return pairs if k is None else pairs[:k]


def within_month_with_interval(y, score, month):
    """Return `(score, interval)` as printed text: the within-month ROC AUC, and its 95% interval as `low to high`.

    The interval resamples the calls inside each month, as the forward score does. For one month it is the interval of
    that month's ROC AUC.
    """
    low, high = within_month_auc_interval(y, score, month)
    return report.score(within_month(y, score, month, roc_auc_by_hand)), f"{report.score(low)} to {report.score(high)}"
