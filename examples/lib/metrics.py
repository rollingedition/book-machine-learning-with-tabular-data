"""The metrics the book uses, written out so a reader can follow each one.

Each function takes the labels `y` (0 or 1) and the model's scores, and returns a plain number. Ties are handled as
the docstring of each function says. Chapter 2 checks these against scikit-learn's functions to three decimals;
from chapter 3 on, the book uses scikit-learn's functions.

Every ranking sorts from the highest score to the lowest and breaks a tie by row order (`rank_order`). The sort is
stable, so the order of tied calls is the order of the rows, on every machine.
"""
import math

from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
from scipy.stats import rankdata


def rank_order(score):
    """Return the row positions sorted from the highest score to the lowest, ties in row order.

    A stable sort on the negated scores does both: the largest score comes first, and two equal scores keep the
    order their rows have in the file. `np.argsort` on the scores alone would not keep that order for ties.
    """
    return np.argsort(-np.asarray(score), kind="stable")


def confusion_counts(y, pred):
    """Return `(true_positive, false_positive, false_negative, true_negative)` as integers.

    `pred` is the 0 or 1 decision: 1 means the call is made.
    """
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    true_positive = int(np.sum(y & pred))
    false_positive = int(np.sum(~y & pred))
    false_negative = int(np.sum(y & ~pred))
    true_negative = int(np.sum(~y & ~pred))
    return true_positive, false_positive, false_negative, true_negative


def precision_recall(y, pred):
    """Return `(precision, recall)` for the 0 or 1 decision `pred`.

    Precision is the subscribed calls among the calls made. Recall is the subscribed calls among all subscribed
    calls. Raises an error when no call is made or no call is subscribed, since either division would be zero.
    """
    true_positive, false_positive, false_negative, _ = confusion_counts(y, pred)
    calls_made = true_positive + false_positive
    subscribed = true_positive + false_negative
    if calls_made == 0 or subscribed == 0:
        raise ValueError("precision and recall need at least one call made and one subscribed call")
    return true_positive / calls_made, true_positive / subscribed


def roc_auc_by_hand(y, score):
    """Return the ROC AUC: the chance a random subscriber scores above a random non-subscriber.

    The rank formula. Rank every call by score, with a tie given the average of its ranks, so a tie counts half.
    Then the sum of the subscribers' ranks, less the smallest it could be, divided by the number of pairs (the
    subscribers times the non-subscribers). Raises an error when one class is missing.
    """
    y = np.asarray(y).astype(bool)
    positives = int(np.sum(y))
    negatives = len(y) - positives
    if positives == 0 or negatives == 0:
        raise ValueError("ROC AUC needs both subscribed and non-subscribed calls")
    ranks = rankdata(np.asarray(score), method="average")
    # The subscribers' ranks add up to at least 1 + 2 + ... + positives. The excess over that is the number of
    # (subscriber, non-subscriber) pairs in which the subscriber scores higher, counting a tie as half.
    smallest_rank_sum = positives * (positives + 1) / 2
    return (float(np.sum(ranks[y])) - smallest_rank_sum) / (positives * negatives)


def average_precision_by_hand(y, score):
    """Return the average precision: the sum of precision times the change in recall, over the thresholds.

    Walk down the scores from the highest. At each distinct score (a threshold), take the precision and recall of
    calling every call at or above it. Average precision adds up, over the thresholds, the precision times the rise
    in recall since the threshold before. Tied calls share one threshold, so they are added together. This is
    scikit-learn's `average_precision_score`.
    """
    y = np.asarray(y).astype(int)
    total_positives = int(np.sum(y))
    if total_positives == 0:
        raise ValueError("average precision needs at least one subscribed call")
    order = rank_order(score)
    sorted_y = y[order]
    sorted_score = np.asarray(score)[order]
    # The last position of each run of equal scores: the calls made at that threshold are all calls up to there.
    changes = np.flatnonzero(np.diff(sorted_score) != 0)
    threshold_ends = np.append(changes, len(sorted_score) - 1)
    true_positives = np.cumsum(sorted_y)[threshold_ends]
    calls_made = threshold_ends + 1
    precision = true_positives / calls_made
    recall = true_positives / total_positives
    recall_rise = np.diff(np.concatenate([[0.0], recall]))
    return float(np.sum(recall_rise * precision))


def log_loss_by_hand(y, p):
    """Return the mean negative log likelihood of the labels, with probabilities clipped as scikit-learn clips them.

    Each probability is kept between float64 machine epsilon and one minus that epsilon. Without the clip, a
    probability of exactly 0 for a subscriber would give an infinite loss. scikit-learn 1.10 clips the same way and
    has no `eps` argument.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    eps = np.finfo(np.float64).eps
    p = np.clip(p, eps, 1 - eps)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def brier_by_hand(y, p):
    """Return the Brier score: the mean squared difference between each probability and its 0 or 1 label."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def budget_size(n, share):
    """Return how many calls a budget of `share` makes out of `n` calls: `floor(share * n + 0.5)`.

    The rounding is half up, so 0.10 of 15 calls is 2 (1.5 rounds up). The result can be zero for a tiny share;
    `found_at_budget` raises an error then, rather than returning a precision over no calls.
    """
    return math.floor(share * n + 0.5)


def found_at_budget(y, score, share):
    """Return `(calls, found, precision)` for the top `share` of calls by score.

    `calls` is the budget size from `budget_size`. `found` is the number of subscribed calls among the top calls.
    `precision` is `found` divided by `calls`. Ties are broken by row order, as in `rank_order`.
    """
    y = np.asarray(y).astype(int)
    calls = budget_size(len(y), share)
    if calls < 1:
        raise ValueError("a call budget needs at least one call")
    top = rank_order(score)[:calls]
    found = int(np.sum(y[top]))
    return calls, found, found / calls


def within_month(y, score, month, metric):
    """Return `metric(y, score)` computed within each month and averaged, weighted by each month's number of calls.

    `month` holds one label per call (the `call_month` strings, or any labels that sort). Each month's calls are
    scored with `metric` alone, so the score ranks calls against the other calls of their own month, and the month's
    level does not enter. The months are taken in sorted order, so the sum is the same on every run. The result is
    `sum(n_month * metric_month) / sum(n_month)`. A month with one class raises the error `metric` raises for it.
    """
    y = np.asarray(y)
    score = np.asarray(score)
    month = np.asarray(month)
    total = 0.0
    calls = 0
    for label in np.unique(month):
        rows = month == label
        size = int(np.sum(rows))
        total += metric(y[rows], score[rows]) * size
        calls += size
    return float(total / calls)


def found_within_month(y, score, month, share):
    """Return `(calls, found, precision)` for the top `share` of each month's calls, summed over the months.

    `found_at_budget` is applied inside each month, so each month makes its own budget (`budget_size` of its own
    number of calls, ties broken by row order). `calls` and `found` are the sums over the months, and `precision` is
    `found / calls`. Months are taken in sorted order. A month too small for any call under `share` raises the error
    `found_at_budget` raises for it.
    """
    y = np.asarray(y)
    score = np.asarray(score)
    month = np.asarray(month)
    total_calls = 0
    total_found = 0
    for label in np.unique(month):
        rows = month == label
        calls, found, _ = found_at_budget(y[rows], score[rows], share)
        total_calls += calls
        total_found += found
    return total_calls, total_found, total_found / total_calls
