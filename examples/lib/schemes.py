"""The shared scoring of chapter 3's scheme comparisons: one summary for every validation scheme, and the later calls.

Every scheme is summarised the same way: the ROC AUC inside each of its validation folds, averaged with weights equal
to the calls in each fold. That is `lib.metrics.within_month` with the fold number in place of the month. For forward
folds each fold is one month, so this is the within-month score, the book's forward score. For random and grouped
folds a fold can hold several months, so its ROC AUC still mixes their levels; the examples say so.

The later calls are scored two ways: pooled over all of them, and within each later month that has enough calls of
both classes (`SCORABLE_MINIMUM`). `month_average` gives each call its month's mean prediction, the reference that
shows what pooling adds.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit

from lib.intervals import bootstrap_interval, within_month_interval
from lib.metrics import roc_auc_by_hand, within_month
from lib.report import count as printed_count
from lib.report import score as printed_score
from lib.splits import FORWARD_MONTHS, fit_hgb, fold_scores, forward_folds, grouped_folds, random_folds

# A later month is scored within only if it has at least this many calls, and both classes.
SCORABLE_MINIMUM = 100

# The metric of the within-month intervals. Each interval takes 2,000 resamples, and each resample scores every month,
# so the hand-written ROC AUC is used there: it is about ten times faster than scikit-learn's and agrees with it to
# rounding error (`examples/lib/metrics.py`). The printed point scores use scikit-learn's functions.
INTERVAL_METRIC = roc_auc_by_hand


def schemes(X, y, months):
    """Return the four validation schemes as a dict of name to a list of `(train, valid)` position pairs.

    Random stratified 5-fold, grouped 5-fold by month, row-order 4-fold (scikit-learn's TimeSeriesSplit on the file
    order) and forward by month. Every value is a list, so each scheme can be walked more than once.
    """
    return {
        "random": random_folds(y),
        "grouped": grouped_folds(months),
        "row-order": list(TimeSeriesSplit(n_splits=4).split(X)),
        "forward": forward_folds(months, FORWARD_MONTHS),
    }


def fold_numbers(folds, rows):
    """Return the fold number (0, 1, ...) of each row, and -1 for a row that no fold validates.

    `folds` is a list of `(train, valid)` position pairs. `rows` is the number of rows of the development frame.
    """
    numbers = np.full(rows, -1)
    for number, (_, valid_index) in enumerate(folds):
        numbers[valid_index] = number
    return numbers


def within_fold_roc_auc(y, score, numbers):
    """Return the ROC AUC inside each fold, averaged with weights equal to the calls in each fold.

    `numbers` is `fold_numbers`' output; the rows numbered -1 are left out. For forward folds this is the within-month
    score. `y` and `score` are over every row of the development frame.
    """
    covered = numbers >= 0
    return within_month(np.asarray(y)[covered], np.asarray(score)[covered], numbers[covered], roc_auc_score)


def within_fold_interval(y, score, numbers, n=settings.BOOTSTRAP):
    """Return the percentile interval `(low, high)` of `within_fold_roc_auc`, resampling calls inside each fold."""
    covered = numbers >= 0
    return within_month_interval(
        np.asarray(y)[covered], np.asarray(score)[covered], numbers[covered], INTERVAL_METRIC, n=n
    )


def month_average(score, month):
    """Return the score that gives each call the mean score of its own month: the month-average reference.

    It ranks no call against another in its month, so its within-month ROC AUC is 0.5 on every month. Its pooled ROC
    AUC changes only with the months' levels.
    """
    score = np.asarray(score, dtype=float)
    month = np.asarray(month)
    reference = np.empty(len(score))
    for label in np.unique(month):
        rows = month == label
        reference[rows] = score[rows].mean()
    return reference


def boundary_lines(folds, months):
    """Return `(label, text)` pairs for each split of a row-order scheme: its last training month, and how many of
    its validation calls fall in that same month. A count above zero means the cut falls inside a month.

    The months are the `call_month` strings of the development rows; the rows of a row-order split are in file order,
    which sorts by month, so the last training month is the largest label among the training rows.
    """
    months = np.asarray(months)
    lines = []
    for number, (train_index, valid_index) in enumerate(folds, start=1):
        last = months[train_index].max()
        inside = int(np.sum(months[valid_index] == last))
        lines.append((f"row-order split {number} last training month", last))
        lines.append((f"row-order split {number} validation calls in that month", printed_count(inside)))
    return lines


def scheme_within_fold(X, y, months):
    """Return the within-fold ROC AUC of each of the four schemes, as a dict of name to value (18 fits in all)."""
    values = {}
    for name, folds in schemes(X, y, months).items():
        _, pooled = fold_scores(fit_hgb, X, y, folds)
        values[name] = within_fold_roc_auc(y, pooled, fold_numbers(folds, len(y)))
    return values


def reference_lines(y, predicted, month):
    """Return `(label, text)` pairs for the month-average reference of `predicted`: its pooled and within-month ROC AUC."""
    reference = month_average(predicted, month)
    return [
        ("month-average reference, pooled ROC AUC", printed_score(roc_auc_score(y, reference))),
        ("month-average reference, within-month ROC AUC", printed_score(within_month(y, reference, month, roc_auc_score))),
    ]


def within_month_lines(prefix, y, predicted, month):
    """Return `(label, text)` pairs for the within-month ROC AUC of `predicted` and its interval, ready to print.

    `month` groups the calls: each month is scored alone and the scores are averaged with weights equal to the calls.
    `prefix` starts each label, such as "forward" or "later". Every month needs both classes.
    """
    low, high = within_month_interval(y, predicted, month, INTERVAL_METRIC)
    return [
        (f"{prefix} within-month ROC AUC", printed_score(within_month(y, predicted, month, roc_auc_score))),
        (f"{prefix} within-month interval", f"{printed_score(low)} to {printed_score(high)}"),
    ]


def pooled_lines(prefix, y, predicted):
    """Return `(label, text)` pairs for the pooled ROC AUC of `predicted` over every call given, and its interval."""
    low, high = bootstrap_interval(y, predicted, roc_auc_score)
    return [
        (f"{prefix} pooled ROC AUC", printed_score(roc_auc_score(y, predicted))),
        (f"{prefix} pooled interval", f"{printed_score(low)} to {printed_score(high)}"),
    ]


def scorable_calls(y, predicted, month):
    """Return `(y, predicted, month, scored, left_out)`: the calls of the months that can be scored within, and the
    counts of months scored and left out.

    A month can be scored within only if it has at least `SCORABLE_MINIMUM` calls and both classes. A month that fails
    either test is left out whole.
    """
    y = np.asarray(y).astype(int)
    month = np.asarray(month)
    keep = np.zeros(len(y), dtype=bool)
    scored = 0
    left_out = 0
    for label in np.unique(month):
        rows = month == label
        labels = y[rows]
        if rows.sum() >= SCORABLE_MINIMUM and labels.min() != labels.max():
            keep |= rows
            scored += 1
        else:
            left_out += 1
    return y[keep], np.asarray(predicted)[keep], month[keep], scored, left_out
