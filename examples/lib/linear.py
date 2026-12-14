"""The linear model of chapter 5, built from numpy first and then from scikit-learn.

`standardise_fit` learns the mean and scale of a training fold, as `StandardScaler` does. `logistic_gd` fits a
penalised logistic regression by full-batch gradient descent: the same objective as `LogisticRegression(alpha=...)`,
with the intercept unpenalised. `step_size` gives the step that makes that descent converge. `odds_ratio_per_unit`
turns a slope on standardised columns into an odds ratio per raw unit. `make_logistic` returns the scikit-learn
estimator that every later logistic regression in the book uses. `forward_scores` and the two printers score and compare
models on the forward folds, the way every chapter-5 comparison does.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.intervals import established, within_month_interval, within_month_paired
from lib.metrics import roc_auc_by_hand, within_month
from lib.splits import FORWARD_MONTHS, forward_months, forward_predictions

FINAL_ALPHA = 10000.0  # the penalty chapter 5's final logistic regression uses (`alpha-path`, `linear-or-boosting`)


def standardise_fit(X):
    """Return `(mean, scale)` of each column of `X`, learned from `X` alone.

    `scale` is the population standard deviation (dividing by the row count, not one less), and a constant column gets
    scale 1, as `StandardScaler` does. Call it on the training rows only, then scale the validation rows with the same
    two arrays.
    """
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale == 0, 1.0, scale)
    return mean, scale


def step_size(X, alpha):
    """Return the gradient step `1 / L` for `logistic_gd` on the matrix `X` (without its intercept column).

    `L` bounds the curvature of the penalised log loss: a quarter of the largest eigenvalue of the design matrix's
    cross-product, plus `alpha`. A step of `1 / L` never overshoots, so the descent settles.
    """
    X = np.asarray(X, dtype=float)
    design = np.column_stack([np.ones(len(X)), X])
    largest = np.linalg.eigvalsh(design.T @ design).max()
    return 1.0 / (0.25 * largest + alpha)


def logistic_gd(X, y, lr, steps, alpha):
    """Return the coefficients, intercept first, of a logistic regression fitted by gradient descent.

    `X` is the matrix of already standardised columns and `y` the 0/1 labels. Each step moves every coefficient
    against the gradient of the sum of log losses plus `alpha / 2` times the squared slopes; the intercept is not
    penalised. `lr` is the step (use `step_size`), and `steps` the number of full-batch steps. The result matches
    `LogisticRegression(alpha=alpha)` to three decimals at 100 steps on this book's data (TB-17).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    design = np.column_stack([np.ones(len(y)), X])
    penalty = np.full(design.shape[1], float(alpha))
    penalty[0] = 0.0
    w = np.zeros(design.shape[1])
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(design @ w)))
        gradient = design.T @ (p - y) + penalty * w
        w = w - lr * gradient
    return w


def odds_ratio_per_unit(coef, scale):
    """Return the odds ratio for one raw unit of each column, from slopes on standardised columns.

    A slope `coef` on a column scaled by `scale` changes the log odds by `coef / scale` per raw unit, so the odds are
    multiplied by `exp(coef / scale)`. Pass the slopes without the intercept, in the order of the columns.
    """
    return np.exp(np.asarray(coef, dtype=float) / np.asarray(scale, dtype=float))


def make_logistic(alpha=1.0):
    """Return an unfitted logistic regression with penalty `alpha` and the book's convergence settings.

    `alpha` is the inverse of scikit-learn's older `C` (`alpha = 1 / C`); `alpha = 1.0` is the old `C = 1.0`. The
    tolerance is tight so a pipeline and a standalone fit agree to three decimals (TB-22), and `max_iter` is large
    enough that no fit in the book stops early. The estimator is the one the book's pipelines end with.
    """
    return LogisticRegression(alpha=alpha, tol=1e-10, max_iter=1000)


def make_final_logistic():
    """Return the unfitted final logistic regression of chapter 5, built as `linear-or-boosting` builds it.

    It is the one-hot and scaled pipeline of `onehot_scaled_pipeline` on the numeric and categorical columns of
    `lib.data`, with `age` as a spline and the penalty `FINAL_ALPHA`, the values `alpha-path` and `age-spline` chose.
    The pipeline is fitted on the rows it is given, so a caller fits it on a training fold only. Chapters 6 to 10 use
    this function as their reference logistic regression.
    """
    from lib.features import onehot_scaled_pipeline  # imported here: lib.features imports this module
    return onehot_scaled_pipeline(NUMERIC, CATEGORICAL, alpha=FINAL_ALPHA, spline_column="age")


def forward_scores(make_model, X, y, months):
    """Return the pooled forward scores of a fresh `make_model()` fitted on each fold's training calls, in row order.

    The folds are those of `lib.splits` (four validation months, each trained on the earlier months only). The model
    must have `fit` and `predict_proba`; its score is the probability of the second class. The scores are pooled over
    the forward calls; every score and difference printed from them is within-month (see `print_score`).
    """
    def fit_predict(X_train, y_train, X_valid):
        model = make_model()
        model.fit(X_train, y_train)
        return model.predict_proba(X_valid)[:, 1]
    return forward_predictions(fit_predict, X, y, months)


def forward_rows(y, months):
    """Return the labels and month labels of the forward calls, in the order `forward_scores` returns its scores."""
    y = np.asarray(y)
    months = np.asarray(months)
    keep = np.isin(months, FORWARD_MONTHS)
    return y[keep], forward_months(months)


def print_score(label, y, months, scores):
    """Print one within-month forward score with its bootstrap interval and count of calls (the book's
    within-month forward score).

    `y` and `months` are the development labels and month labels; `scores` are the pooled forward scores.
    """
    y_fwd, month_fwd = forward_rows(y, months)
    value = within_month(y_fwd, scores, month_fwd, roc_auc_by_hand)
    low, high = within_month_interval(y_fwd, scores, month_fwd, roc_auc_by_hand)
    report.show(label, f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)}; "
                       f"{report.count(len(y_fwd))} calls)")


def print_difference(label, y, months, first, second):
    """Print the within-month paired difference `first - second` with its interval and the verdict."""
    y_fwd, month_fwd = forward_rows(y, months)
    difference, low, high = within_month_paired(y_fwd, first, second, month_fwd, roc_auc_by_hand)
    # An end that rounds to 0.000 at three decimals would hide its sign, so such a line prints four decimals.
    digits = 4 if round(low, 3) == 0 or round(high, 3) == 0 else 3
    report.show(label, f"{difference:.{digits}f} (95% interval {low:.{digits}f} to {high:.{digits}f}; "
                       f"{report.count(len(y_fwd))} calls)")
    report.show("verdict", "established: the paired interval excludes 0" if established(low, high)
                else "no difference that this data can show: the paired interval includes 0")


def odds_readings(model, numeric, categorical, level_column, level, reference):
    """Return the odds ratios of a fitted `onehot_scaled_pipeline` model, read in its raw units.

    The result is `(ratios, level_ratio)`: `ratios` holds one odds ratio per raw unit for each column of `numeric`, in
    that order, and `level_ratio` is the odds ratio of `level` against `reference` in the one-hot block of
    `level_column`. The numeric columns come first in the pipeline's output, so the first slopes belong to them.
    """
    slopes = model.named_steps["logistic"].coef_[0]
    scaler = model.named_steps["columns"].named_transformers_["numeric"].named_steps["scale"]
    ratios = odds_ratio_per_unit(slopes[:len(numeric)], scaler.scale_)
    encoder = model.named_steps["columns"].named_transformers_["categorical"]
    column = list(categorical).index(level_column)
    levels = list(encoder.categories_[column])
    start = len(numeric) + sum(len(cats) for cats in encoder.categories_[:column])
    level_ratio = np.exp(slopes[start + levels.index(level)] - slopes[start + levels.index(reference)])
    return ratios, level_ratio


def development_calls():
    """Return `(dev, y, y_fwd, month_fwd, path)`: the development calls of `lib.data`, their labels, the labels and month
    labels of the forward calls (as `forward_rows` gives them), and `path`, a function of `alpha` that returns the
    forward scores of the final model's pipeline at that penalty."""
    from lib.features import onehot_scaled_pipeline  # imported here: lib.features imports this module
    df = load_calls()
    dev = df[development_mask(df)].reset_index(drop=True)
    y = dev[TARGET].to_numpy()
    months = dev["call_month"].to_numpy()
    y_fwd, month_fwd = forward_rows(y, months)
    X = dev[list(NUMERIC) + list(CATEGORICAL)]

    def path(alpha):
        return forward_scores(
            lambda: onehot_scaled_pipeline(NUMERIC, CATEGORICAL, alpha, spline_column="age"), X, y, months)
    return dev, y, y_fwd, month_fwd, path


def forward_metrics(y_fwd, month_fwd):
    """Return `(auc, paired, interval)` on the forward calls: the within-month ROC AUC of a score array, the paired
    within-month difference of two arrays, and the 95% interval of the AUC. Each takes the scores only."""
    def auc(scores):
        return within_month(y_fwd, scores, month_fwd, roc_auc_by_hand)

    def paired(first_scores, second_scores):
        return within_month_paired(y_fwd, first_scores, second_scores, month_fwd, roc_auc_by_hand)

    def interval(scores):
        return within_month_interval(y_fwd, scores, month_fwd, roc_auc_by_hand)
    return auc, paired, interval


def paired_verdict(low, high):
    """Return the verdict for a paired interval: established when it excludes 0."""
    return ("established: the paired interval excludes 0" if established(low, high)
            else "no difference that this data can show: the paired interval includes 0")


def c_argument_check(dev, y):
    """Return `(warning, text, largest)` for the old `C` argument on the numeric columns of the calls before March 2009:
    the class of the warning `LogisticRegression(C=1.0)` raises, its message, and the largest coefficient difference
    from `alpha=1.0`. The two fits must agree, so the function asserts that difference is tiny."""
    early = dev["call_month"] < "2009-03"
    Z = StandardScaler().fit_transform(dev.loc[early, list(NUMERIC)].to_numpy(dtype=float))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with_c = LogisticRegression(C=1.0, tol=1e-10, max_iter=1000).fit(Z, y[early])
    with_alpha = LogisticRegression(alpha=1.0, tol=1e-10, max_iter=1000).fit(Z, y[early])
    largest = float(np.max(np.abs(with_c.coef_ - with_alpha.coef_)))
    assert largest < 1e-6, "C = 1 and alpha = 1 should fit the same coefficients"
    return caught[0].category.__name__, str(caught[0].message).split(" Note that")[0], largest
