"""Bootstrap intervals over calls, for any metric of the form `metric(y, score) -> float` .

The method is the percentile bootstrap. Draw as many resamples of the calls as asked, with replacement, compute the
metric on each, and take the 2.5% and 97.5% points. The resampling unit is the call (a row). Calls are treated as
independent, which the book says is a limit: calls in one month share the economic columns.

Every function creates its own generator from the seed, so the order of the calls in a session does not change the
interval. A resample with no subscribed call or no other call has no ROC AUC, so it is drawn again from the same
generator. This keeps the number of resamples fixed.
"""
from lib import SEED, settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np

from lib.metrics import within_month


def _draw_resample(y, generator):
    """Return the row positions of one resample, drawn again while it has only one class.

    `y` holds 0 and 1. A resample must hold at least one of each, or ROC AUC is undefined. The redraw uses the same
    generator, so the sequence of resamples stays fixed.
    """
    rows = len(y)
    while True:
        positions = generator.integers(0, rows, rows)
        labels = y[positions]
        if labels.min() != labels.max():
            return positions


def _percentile_interval(values):
    """Return the 2.5% and 97.5% points of `values` as floats, `(low, high)`."""
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_interval(y, score, metric, n=settings.BOOTSTRAP, seed=SEED):
    """Return the percentile interval `(low, high)` of `metric(y, score)`, from `n` bootstrap resamples of the calls.

    `metric` is a function taking `(y, score)` and returning a number, for example `roc_auc_by_hand`. The same
    `seed` gives the same interval on every run. The point estimate on the full set is not part of the return
    value: the caller computes it with `metric` directly and prints it beside the interval.
    """
    y = np.asarray(y).astype(int)
    score = np.asarray(score)
    generator = np.random.default_rng(seed)
    values = np.empty(n)
    for i in range(n):
        positions = _draw_resample(y, generator)
        values[i] = metric(y[positions], score[positions])
    return _percentile_interval(values)


def paired_interval(y, score_a, score_b, metric, n=settings.BOOTSTRAP, seed=SEED):
    """Return `(difference, low, high)` for `metric(y, score_a) - metric(y, score_b)`, with a paired interval.

    Both models are scored on the same resampled calls, and the difference is taken within each resample. The two
    models then meet the same hard and easy calls, so the interval for the difference is narrower than
    it would be if the two scores were resampled independently. `difference` is the full-set difference, not the mean of the resamples.
    """
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    difference = metric(y, score_a) - metric(y, score_b)
    generator = np.random.default_rng(seed)
    differences = np.empty(n)
    for i in range(n):
        positions = _draw_resample(y, generator)
        differences[i] = (
            metric(y[positions], score_a[positions]) - metric(y[positions], score_b[positions])
        )
    low, high = _percentile_interval(differences)
    return difference, low, high


def independent_interval(y, score_a, score_b, metric, n=settings.BOOTSTRAP, seed=SEED):
    """Return `(difference, low, high)` for `metric(y, score_a) - metric(y, score_b)`, each score resampled on its own.

    Each of the `n` resamples draws its own calls for `score_a`, from a generator seeded with `seed`, and its own calls
    for `score_b`, from a generator seeded with `seed + 1`. The difference is the metric on the first resample minus the
    metric on the second, so no resample is shared by the two scores. The interval is therefore wider than
    `paired_interval` gives for the same difference, as far as the two scores do not rise and fall together across
    resamples. `difference` is the full-set difference, as in `paired_interval`. The same `seed` gives the same interval
    on every run.
    """
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    difference = metric(y, score_a) - metric(y, score_b)
    generator_a = np.random.default_rng(seed)
    generator_b = np.random.default_rng(seed + 1)
    differences = np.empty(n)
    for i in range(n):
        positions_a = _draw_resample(y, generator_a)
        positions_b = _draw_resample(y, generator_b)
        differences[i] = metric(y[positions_a], score_a[positions_a]) - metric(y[positions_b], score_b[positions_b])
    low, high = _percentile_interval(differences)
    return difference, low, high


# How many times a month's resample is drawn again while it has only one class, before the draw is given up.
_MAX_REDRAWS = 1000


def _rows_by_month(y, month_codes):
    """Return the row positions of each month, in the order of the month codes, checking that each month has both classes.

    `month_codes` gives each call a small integer, so the months come in sorted order. A month without both classes
    cannot be resampled into a within-month metric, so the error is raised here, before the loop starts.
    """
    rows = []
    for code in np.unique(month_codes):
        positions = np.flatnonzero(month_codes == code)
        if y[positions].min() == y[positions].max():
            raise ValueError("a month has only one class; every month needs both subscribed and other calls")
        rows.append(positions)
    return rows


def _within_month_resample(y, rows_by_month, generator):
    """Return the row positions of one within-month resample: each month's calls drawn with replacement.

    Each month keeps its own number of calls, so a month's resample is as large as the month. A month's draw with
    one class is drawn again from the same generator, at most `_MAX_REDRAWS` times, so the sequence stays fixed.
    The positions are grouped by month, in sorted order.
    """
    parts = []
    for rows in rows_by_month:
        size = len(rows)
        for _ in range(_MAX_REDRAWS):
            draw = rows[generator.integers(0, size, size)]
            labels = y[draw]
            if labels.min() != labels.max():
                break
        else:
            raise ValueError("a month's resample kept one class; the month needs more calls of each class")
        parts.append(draw)
    return np.concatenate(parts)


def within_month_interval(y, score, month, metric, n=settings.BOOTSTRAP, seed=SEED):
    """Return the percentile interval `(low, high)` of `within_month(y, score, month, metric)`, from `n` resamples.

    Each resample draws the calls of every month with replacement, inside that month, so each month keeps its size.
    `within_month` is recomputed on each resample. `metric` is a function taking `(y, score)`, such as
    `roc_auc_by_hand`. Every month needs both classes; a resample of a month that comes out with one class is drawn
    again, from the same generator. The same `seed` gives the same interval on every run.
    """
    y = np.asarray(y).astype(int)
    score = np.asarray(score)
    _, month_codes = np.unique(np.asarray(month), return_inverse=True)
    rows_by_month = _rows_by_month(y, month_codes)
    generator = np.random.default_rng(seed)
    values = np.empty(n)
    for i in range(n):
        positions = _within_month_resample(y, rows_by_month, generator)
        values[i] = within_month(y[positions], score[positions], month_codes[positions], metric)
    return _percentile_interval(values)


def within_month_paired(y, score_a, score_b, month, metric, n=settings.BOOTSTRAP, seed=SEED):
    """Return `(difference, low, high)` for the within-month `metric` of `score_a` minus that of `score_b`.

    The two scores are measured on the same within-month resamples as in `within_month_interval`, and the difference
    is taken within each resample. `difference` is the full-set difference, `within_month` of `score_a` minus
    `within_month` of `score_b`, not the mean of the resamples. Each month needs both classes, as above.
    """
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a)
    score_b = np.asarray(score_b)
    _, month_codes = np.unique(np.asarray(month), return_inverse=True)
    rows_by_month = _rows_by_month(y, month_codes)
    difference = within_month(y, score_a, month_codes, metric) - within_month(y, score_b, month_codes, metric)
    generator = np.random.default_rng(seed)
    differences = np.empty(n)
    for i in range(n):
        positions = _within_month_resample(y, rows_by_month, generator)
        codes = month_codes[positions]
        differences[i] = (
            within_month(y[positions], score_a[positions], codes, metric)
            - within_month(y[positions], score_b[positions], codes, metric)
        )
    low, high = _percentile_interval(differences)
    return float(difference), low, high

def established(low, high):
    """Return True when the interval excludes 0, so the difference is established.

    An interval that touches 0 at either end does not exclude it. The text then says "no difference that this data
    can show", and writers never say "better" for such an interval.
    """
    return low > 0 or high < 0
