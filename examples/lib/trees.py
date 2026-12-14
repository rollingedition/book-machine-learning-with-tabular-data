"""Trees and boosting, built from numpy first and then from the libraries' own estimators.

`best_split` finds the cut of one numeric column that most lowers the log loss of the two children it makes, which is
what a decision tree does at each node. `boost_by_hand` boosts trees of a leaf limit, one leaf at a time, with the
Newton step written out, and
`boost_predict` adds up its rounds. The `make_*` functions return the libraries' estimators with the settings the book
uses; each keyword argument replaces one setting.

Every tree here reads the same columns: the numeric columns as they are, and each categorical column as its ordinal
code (`tree_columns`), unless a library reads its own categories (`strings_for_catboost` gives CatBoost its strings).
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from lib import SEED, report
from lib.data import CATEGORICAL, NUMERIC
from lib.features import onehot_scaled_pipeline, ordinal_codes
from lib.intervals import established
from lib.leaks import within_month_draws
from lib.linear import forward_rows, forward_scores, make_final_logistic
from lib.metrics import average_precision_by_hand, roc_auc_by_hand, within_month
from lib.models import make_hgb
from lib.splits import FORWARD_MONTHS

# Bootstrap resamples for the intervals of chapter 6. The two comparison examples pass `settings.BOOTSTRAP` (2,000);
# the other chapter 6 examples use this default.
RESAMPLES = 1000


def _bulk_values(y, score, groups, draws, metric):
    """Return the within-month `metric` (ROC AUC or average precision) of `score` on each resample, in bulk.

    `groups` and `draws` come from `lib.leaks.within_month_draws`, so the resamples are those of `lib.intervals`. Each
    resample's value is a few sums over the score groups: tied scores share one group, as in `roc_auc_by_hand` (a tie
    counts half) and `average_precision_by_hand` (tied calls share one threshold). Each month is weighted by its calls.
    """
    if metric is roc_auc_by_hand:
        descending = False
    elif metric is average_precision_by_hand:
        descending = True
    else:
        raise ValueError("bulk values exist for ROC AUC and average precision only")
    total = sum(len(rows) for rows in groups)
    values = np.zeros(draws[0].shape[0])
    for rows, block in zip(groups, draws):
        month_score = np.asarray(score, dtype=float)[rows]
        order = np.argsort(-month_score if descending else month_score, kind="stable")
        ordered = month_score[order]
        starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        rank = np.empty(len(order), dtype=np.intp)
        rank[order] = np.arange(len(order))
        labels = y[rows][order].astype(float)
        size, n_rows = block.shape[0], len(rows)
        offsets = np.arange(size)[:, None] * n_rows
        counts = np.bincount((rank[block] + offsets).ravel(), minlength=size * n_rows).reshape(size, n_rows)
        positive = counts * labels
        negative = counts - positive
        pos_by_group = np.add.reduceat(positive, starts, axis=1)
        neg_by_group = np.add.reduceat(negative, starts, axis=1)
        if descending:
            tp = np.cumsum(pos_by_group, axis=1)
            seen = tp + np.cumsum(neg_by_group, axis=1)
            precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
            month_value = (precision * pos_by_group).sum(axis=1) / positive.sum(axis=1)
        else:
            below = np.cumsum(neg_by_group, axis=1) - neg_by_group
            pairs = (pos_by_group * (below + 0.5 * neg_by_group)).sum(axis=1)
            month_value = pairs / (positive.sum(axis=1) * negative.sum(axis=1))
        values += month_value * n_rows
    return values / total


def within_score_line(label, y, months, score, metric, n=RESAMPLES):
    """Print one within-month forward score with its interval (`n` resamples) and return its value.

    `score` holds the pooled forward scores in the order `forward_predictions` returns them. `metric` is ROC AUC
    (`roc_auc_by_hand`) or average precision (`average_precision_by_hand`); both are resampled in bulk.
    """
    y_fwd, month_fwd = forward_rows(y, months)
    groups, draws = within_month_draws(y_fwd, month_fwd, n=n)
    value = within_month(y_fwd, score, month_fwd, metric)
    low, high = np.percentile(_bulk_values(y_fwd, score, groups, draws, metric), [2.5, 97.5])
    report.show(label, f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)}; "
                       f"{report.count(len(y_fwd))} calls)")
    return value


def within_difference_lines(y, months, scores, pairs, metric, n=RESAMPLES):
    """Print the within-month paired difference of each `(label, first, second)` in `pairs`, with interval and verdict.

    `scores` maps a name to its pooled forward scores; `first` and `second` are names in it. Each score's resampled
    values are computed once, however many pairs name it. Returns the differences, in the order of `pairs`.
    """
    y_fwd, month_fwd = forward_rows(y, months)
    groups, draws = within_month_draws(y_fwd, month_fwd, n=n)
    values = {}
    differences = []
    for label, first, second in pairs:
        for name in (first, second):
            if name not in values:
                values[name] = _bulk_values(y_fwd, scores[name], groups, draws, metric)
        difference = within_month(y_fwd, scores[first], month_fwd, metric) \
            - within_month(y_fwd, scores[second], month_fwd, metric)
        low, high = np.percentile(values[first] - values[second], [2.5, 97.5])
        report.show(label, f"{report.score(difference)} (95% interval {report.score(low)} to {report.score(high)}; "
                           f"{report.count(len(y_fwd))} calls)")
        report.show("verdict", "established: the paired interval excludes 0" if established(low, high)
                    else "no difference that this data can show: the paired interval includes 0")
        differences.append(float(difference))
    return differences


def within_difference_line(label, y, months, first, second, metric, n=RESAMPLES):
    """Print the within-month paired difference `first - second`, with its interval and verdict; return it."""
    return within_difference_lines(y, months, {"first": first, "second": second},
                                   [(label, "first", "second")], metric, n)[0]


def tree_columns(df):
    """Return the 19 honest columns of `df` as numbers: numeric columns as they are, categorical ones as codes.

    The codes come from `ordinal_codes`, so nothing is fitted and the same frame gives the same codes on any fold.
    """
    return pd.concat([df[NUMERIC].astype(float), ordinal_codes(df, CATEGORICAL)], axis=1)


def strings_for_catboost(df):
    """Return the 19 honest columns of `df`, the categorical ones as strings, as CatBoost is given them."""
    out = df[NUMERIC + CATEGORICAL].copy()
    for col in CATEGORICAL:
        out[col] = out[col].astype(str)
    return out


def _summed_log_loss(k, n):
    """Return the summed log loss of `n` calls of which `k` are subscribed, each predicted at their own rate `k / n`.

    This is `n` times the entropy of the node. A node with no calls, or all of one class, has loss 0.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    rest = n - k
    with np.errstate(divide="ignore", invalid="ignore"):
        return -(np.nan_to_num(k * np.log(k / n)) + np.nan_to_num(rest * np.log(rest / n)))


def best_split(x, y, min_rows=1):
    """Return `(cut, loss)` for the best cut of one numeric column `x` against the 0/1 labels `y`.

    Every cut is a distinct value of `x`: calls with `x <= cut` go left. `loss` is the mean log loss of the two
    children, each predicted at its own subscribed rate, so the loss is lower when the cut separates the labels better.
    Each child must hold at least `min_rows` calls. Ties go to the smaller cut, the first in sorted order. If no cut
    leaves `min_rows` calls on each side, the result is `(None, inf)`.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    ys = y[order]
    cuts = np.unique(xs)[:-1]
    left_n = np.searchsorted(xs, cuts, side="right")
    left_k = np.cumsum(ys)[left_n - 1]
    n = len(y)
    total_k = ys.sum()
    keep = (left_n >= min_rows) & (n - left_n >= min_rows)
    if not keep.any():
        return None, np.inf
    loss = (_summed_log_loss(left_k, left_n) + _summed_log_loss(total_k - left_k, n - left_n)) / n
    loss = np.where(keep, loss, np.inf)
    best = int(np.argmin(loss))
    return float(cuts[best]), float(loss[best])


def _fill(node, X, rows, out):
    """Write each row's value into `out`, walking the tree node by node on the row positions `rows`."""
    if "value" in node:
        out[rows] = node["value"]
        return
    go_left = X[rows, node["feature"]] <= node["cut"]
    _fill(node["left"], X, rows[go_left], out)
    _fill(node["right"], X, rows[~go_left], out)


def predict_tree(tree, X):
    """Return the value of each row of `X` (a 2-D array) at the leaf it reaches in `tree`."""
    X = np.asarray(X, dtype=float)
    out = np.empty(len(X))
    _fill(tree, X, np.arange(len(X)), out)
    return out


def _best_newton_split(X, g, h, rows, min_rows, l2, min_hess):
    """Return `(gain, column, cut)` for the best split of the calls in `rows`, or None if no split gains.

    The gain is the Newton gain `G_L^2 / (H_L + l2) + G_R^2 / (H_R + l2) - G^2 / (H + l2)`, with `G` the summed gradient
    and `H` the summed hessian. A side needs `min_rows` calls and a hessian of at least `min_hess`. Ties go to the
    earlier column, then the smaller cut.
    """
    G = g[rows].sum()
    H = h[rows].sum()
    best = None
    for j in range(X.shape[1]):
        x = X[rows, j]
        order = np.argsort(x, kind="stable")
        xs = x[order]
        gl = np.cumsum(g[rows][order])
        hl = np.cumsum(h[rows][order])
        last = np.flatnonzero(np.diff(xs) > 0)  # the left side ends at the last call of a distinct value
        if len(last) == 0:
            continue
        n_left = last + 1
        n_right = len(rows) - n_left
        G_left = gl[last]
        H_left = hl[last]
        G_right = G - G_left
        H_right = H - H_left
        ok = (n_left >= min_rows) & (n_right >= min_rows) & (H_left >= min_hess) & (H_right >= min_hess)
        if not ok.any():
            continue
        gain = G_left**2 / (H_left + l2) + G_right**2 / (H_right + l2) - G**2 / (H + l2)
        gain = np.where(ok, gain, -np.inf)
        k = int(np.argmax(gain))
        if gain[k] > 0 and (best is None or gain[k] > best[0]):
            best = (float(gain[k]), j, float(xs[last[k]]))
    return best


def _grow_newton_tree(X, g, h, max_leaves, min_rows, l2, min_hess, lr):
    """Grow one boosting tree best-first up to `max_leaves` leaves; each leaf value is `-G / (H + l2)` times `lr`."""
    root = {}
    everything = np.arange(len(g))
    frontier = [(root, everything, _best_newton_split(X, g, h, everything, min_rows, l2, min_hess))]
    while len(frontier) < max_leaves:
        options = [(split[0], -k, k) for k, (_, _, split) in enumerate(frontier) if split is not None]
        if not options:
            break
        _, _, k = max(options)
        node, rows, (gain, j, cut) = frontier[k]
        go_left = X[rows, j] <= cut
        node.update({"feature": j, "cut": cut, "left": {}, "right": {}})
        left_rows = rows[go_left]
        right_rows = rows[~go_left]
        frontier[k] = (node["left"], left_rows,
                       _best_newton_split(X, g, h, left_rows, min_rows, l2, min_hess))
        frontier.append((node["right"], right_rows,
                         _best_newton_split(X, g, h, right_rows, min_rows, l2, min_hess)))
    for node, rows, _ in frontier:
        node["value"] = float(-g[rows].sum() / (h[rows].sum() + l2) * lr)
    return root


def boost_by_hand(X, y, rounds, lr, max_leaves, min_rows, l2=0.0, min_hess=1e-3):
    """Return `(base, trees)`: a boosted logistic model written with numpy, the way the library's boosting works.

    The raw score starts at the log odds of the training subscribed rate, `base`. Each round takes the log loss gradient
    `g = p - y` and hessian `h = p (1 - p)` at the current probabilities `p`, grows one tree best-first to `max_leaves`
    leaves with `min_rows` calls per leaf, and adds each leaf's Newton value `-G / (H + l2)` times `lr` to the raw
    score. `boost_predict` gives the probabilities after any number of rounds. The steps are the ones
    `HistGradientBoostingClassifier` takes, so on the same columns, bins and settings they agree (TB-45, TB-46).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rate = y.mean()
    base = float(np.log(rate / (1 - rate)))
    raw = np.full(len(y), base)
    trees = []
    for _ in range(rounds):
        p = 1.0 / (1.0 + np.exp(-raw))
        g = p - y
        h = p * (1 - p)
        tree = _grow_newton_tree(X, g, h, max_leaves, min_rows, l2, min_hess, lr)
        raw = raw + predict_tree(tree, X)
        trees.append(tree)
    return base, trees


def boost_predict(model, X, rounds):
    """Return the subscription probability of each row of `X` from the first `rounds` trees of `model`.

    `model` is the `(base, trees)` pair `boost_by_hand` returns.
    """
    base, trees = model
    raw = np.full(len(X), base)
    for tree in trees[:rounds]:
        raw = raw + predict_tree(tree, X)
    return 1.0 / (1.0 + np.exp(-raw))


def make_tree(depth, **overrides):
    """Return an unfitted `DecisionTreeClassifier` of `depth`, with a fixed random state; keywords replace settings."""
    params = {"max_depth": depth, "random_state": SEED}
    return DecisionTreeClassifier(**{**params, **overrides})


def make_forest(**overrides):
    """Return an unfitted random forest with the book's settings: 100 trees, leaves of 20 calls, `sqrt` features.

    `n_jobs=1` because two jobs were not bit-identical (TB-44). The forest reads ordinal codes (`tree_columns`).
    """
    params = {"n_estimators": 100, "min_samples_leaf": 20, "max_features": "sqrt", "n_jobs": 1, "random_state": SEED}
    return RandomForestClassifier(**{**params, **overrides})


def make_lightgbm(**overrides):
    """Return an unfitted `LGBMClassifier` with the book's settings: 100 rounds, 31 leaves, 20 calls per leaf.

    The thread count, determinism and seed come from `settings.LGBM`. Keyword arguments replace any setting.
    """
    params = {**settings.LGBM, "n_estimators": 100, "learning_rate": 0.1, "num_leaves": 31,
              "min_child_samples": 20, "reg_lambda": 0.0, "verbose": -1}
    return LGBMClassifier(**{**params, **overrides})


def make_xgboost(**overrides):
    """Return an unfitted `XGBClassifier` grown leaf-wise to 31 leaves, reading `category` columns natively.

    The thread count, histogram method and seed come from `settings.XGB`. Keyword arguments replace any setting.
    """
    params = {**settings.XGB, "n_estimators": 100, "learning_rate": 0.1, "grow_policy": "lossguide",
              "max_leaves": 31, "max_depth": 0, "enable_categorical": True}
    return XGBClassifier(**{**params, **overrides})


def make_catboost(iterations=100, depth=4, **overrides):
    """Return an unfitted `CatBoostClassifier` with symmetric trees of `depth`, for `iterations` rounds.

    The thread count, seed, and no files written come from `settings.CATBOOST`. Chapter 6 uses 100 rounds at depth 4,
    the setting its thread-repeatability check passed (TB-57).
    """
    return CatBoostClassifier(**{**settings.CATBOOST, "iterations": iterations, "depth": depth, **overrides})


# The rows of `tree-rows-against-logistic` and the three libraries of `libraries-on-forward-folds`, by name.
REFERENCE = "logistic regression (reference)"
DEFAULT = "logistic regression, alpha 1.0 (library default, not chosen on these calls)"
SMALLER = "HistGradientBoostingClassifier, ordinal codes, smaller trees (declared, not searched)"
NATIVE = [
    "HistGradientBoostingClassifier, native categories",
    "LightGBM, native categories",
    "XGBoost, native categories",
]
LIBRARIES = ["HistGradientBoostingClassifier", "LightGBM", "XGBoost"]


def default_penalty_pipeline():
    """Return the one-hot logistic pipeline at the library default penalty, 1.0, with the reference's columns.

    At this penalty the default solver needs about 700 steps; Newton's method reaches the same optimum in a few.
    """
    pipe = onehot_scaled_pipeline(NUMERIC, CATEGORICAL, alpha=1.0, spline_column="age")
    return pipe.set_params(**{pipe.steps[-1][0] + "__solver": "newton-cholesky"})


def tree_row_scores(dev, y, months):
    """Return the pooled forward scores of each row of `tree-rows-against-logistic`, by row name, in print order."""
    honest = list(NUMERIC) + list(CATEGORICAL)
    ordinal = tree_columns(dev)
    return {
        REFERENCE: forward_scores(make_final_logistic, dev[honest], y, months),
        DEFAULT: forward_scores(default_penalty_pipeline, dev[honest], y, months),
        NATIVE[0]: forward_scores(make_hgb, dev[honest], y, months),
        NATIVE[1]: forward_scores(make_lightgbm, dev[honest], y, months),
        NATIVE[2]: forward_scores(make_xgboost, dev[honest], y, months),
        "HistGradientBoostingClassifier, ordinal codes": forward_scores(make_hgb, ordinal, y, months),
        SMALLER: forward_scores(
            lambda: make_hgb(max_leaf_nodes=8, learning_rate=0.05, max_iter=200, min_samples_leaf=100),
            ordinal, y, months),
    }


def library_scores(dev, y, months):
    """Return the pooled forward scores of the three boosting libraries of `libraries-on-forward-folds`, by name.

    Each reads the `category` columns as categories, with the book's settings: 100 rounds, a learning rate of 0.1, 31
    leaves and 20 calls per leaf.
    """
    honest = list(NUMERIC) + list(CATEGORICAL)
    return {
        "HistGradientBoostingClassifier": forward_scores(
            lambda: make_hgb(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=20,
                             l2_regularization=0.0), dev[honest], y, months),
        "LightGBM": forward_scores(make_lightgbm, dev[honest], y, months),
        "XGBoost": forward_scores(make_xgboost, dev[honest], y, months),
    }


def month_roc_lines(name, y, months, score):
    """Print the ROC AUC of `score` on each forward month alone, one line per month, ."""
    y_fwd, month_fwd = forward_rows(y, months)
    for month in FORWARD_MONTHS:
        rows = month_fwd == month
        report.show(f"{name}, ROC AUC on {month} alone", report.score(roc_auc_by_hand(y_fwd[rows], score[rows])))
