"""The leak checks of chapter 4: one column at a time, a level-mean encoding, and a classifier that tells calls apart.

Each check learns only from the rows it is given. `level_means` takes the subscribed rate of each level from those
rows; `adversarial_auc` trains a classifier to tell development calls from later calls, using the later-call flag and
the values of the columns it is given. Two planted candidates carry each call's outcome in their values, so through
them the classifier does read later outcomes. The flag rule is `flags`: a column whose one-column forward score, turned round
(`turned_round`), reaches `ONE_COLUMN_FLAG` is listed. The forward score is the within-month ROC AUC
(`lib.metrics.within_month`), so a column that only marks the month scores 0.5.

The intervals in this module are the percentile bootstrap for ROC AUC, computed in bulk so that a
paired interval over 36,939 calls takes seconds, not minutes. They draw the same resamples as `lib.intervals`, so
their values equal `lib.intervals.paired_interval` and `bootstrap_interval` with `roc_auc_score`.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from lib.intervals import established
from lib.metrics import roc_auc_by_hand, within_month
from lib.models import make_hgb
from lib.data import NUMERIC
from lib.report import count, score
from lib.splits import fit_hgb, fold_scores, forward_predictions, random_folds

# The flag rule of the one-column check: the within-month forward score, turned round. Measured on the forward calls
# (one-column-models and find-the-planted-leak print the scores it reads): the highest honest column is age at 0.557,
# and the two planted columns that leak score 0.916 (followup_code) and 0.932 (account_opened_30d). Any bar between
# those is a choice; 0.800 sits 0.243 above the highest honest column and 0.116 under the lowest leak. The third
# planted column, export_batch, scores 0.503 within month: it is not a forward leak, and the adversarial check catches it.
ONE_COLUMN_FLAG = 0.800
# The adversarial check's bar, for a one-column out-of-fold score (`adversarial_one_column`). It sits between the highest
# of the honest columns that are not economic (month, 0.826) and the lowest column the check must catch (0.971).
ADVERSARIAL_FLAG = 0.900
# A forward score at or above this is a reason to check the columns before celebrating.
TOO_GOOD_FLAG = 0.950

# The same resample settings as lib.settings, repeated here only so the bulk intervals read them in one place.
_RESAMPLES = settings.BOOTSTRAP
_RESAMPLE_CHUNK = 100


def job_education_level(df):
    """Return the combined level `job|education` of each call, as a string array, in row order.

    The 89 combined levels of the development calls are the per-level mean that `level_means` encodes. A combination
    of two columns is one level, so a call's level is known before its call, as both of its columns are.
    """
    return (df["job"].astype(str) + "|" + df["education"].astype(str)).to_numpy()


def level_means(levels_fit, y_fit, levels_apply):
    """Return, for each value of `levels_apply`, the mean of `y_fit` over the rows of `levels_fit` with that level.

    A level that no fitting row has gets the mean of all the fitting rows, so every call has a number. The mean is
    taken from the rows given; nothing else is read. Calling it with the same rows for both arguments encodes each
    row from its own label too, which is what the example's training rows get.
    """
    frame = pd.DataFrame({"level": np.asarray(levels_fit), "y": np.asarray(y_fit, dtype=float)})
    means = frame.groupby("level")["y"].mean()
    overall = float(frame["y"].mean())
    values = pd.Series(np.asarray(levels_apply)).map(means).fillna(overall)
    return values.to_numpy(dtype=float)


def turned_round(auc):
    """Return the ROC AUC of a score read the other way round: `max(auc, 1 - auc)`.

    A one-column score below 0.5 ranks the calls the wrong way round, and the same column read the other way is
    the strength the check measures. The raw score is printed beside this one, never instead of it.
    """
    return max(auc, 1.0 - auc)


def flags(scores, flag=ONE_COLUMN_FLAG):
    """Return the names whose score is at or above `flag`, sorted.

    `scores` maps a column name to its score (the turned-round score for the one-column check). A name with a score
    below the flag is not listed, whatever the score's direction.
    """
    return sorted(name for name, value in scores.items() if value >= flag)


def adversarial_auc(df, cols, later):
    """Return the out-of-fold ROC AUC of a classifier that tells the later calls from the development calls.

    `later` is a boolean array aligned with `df`: True for a later call. The classifier is `make_hgb()` on the columns
    `cols` only, trained in 5 stratified folds (shuffled, seed 0) and scored on the rows it did not see. A score of
    0.5 means the two kinds of call look alike; a score near 1.0 means a model can tell them apart from these columns.
    """
    labels = np.asarray(later).astype(int)
    features = df[list(cols)]
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.SEED)
    pooled = np.zeros(len(labels))
    for train_index, valid_index in splitter.split(features, labels):
        model = make_hgb()
        model.fit(features.iloc[train_index], labels[train_index])
        pooled[valid_index] = model.predict_proba(features.iloc[valid_index])[:, 1]
    return float(roc_auc_score(labels, pooled))


def adversarial_one_column(df, cols, later):
    """Return `(column, out-of-fold ROC AUC)` for each column alone, sorted from the highest score down.

    Each column gets its own out-of-fold classifier, as `adversarial_auc` gives the full set. A tie keeps the order
    the columns were given in, so the listing does not depend on the order of sorting.
    """
    results = [(column, adversarial_auc(df, [column], later)) for column in cols]
    return sorted(results, key=lambda item: -item[1])


def _resample_positions(y, n, seed):
    """Yield blocks of bootstrap resamples, one row per resample, as arrays of call positions.

    The resamples are those of `lib.intervals`: the same generator, the same `n` draws with replacement, and a
    resample with only one class is drawn again from the same generator.
    """
    generator = np.random.default_rng(seed)
    rows = len(y)
    for start in range(0, n, _RESAMPLE_CHUNK):
        size = min(_RESAMPLE_CHUNK, n - start)
        block = np.empty((size, rows), dtype=np.intp)
        for i in range(size):
            while True:
                positions = generator.integers(0, rows, rows)
                labels = y[positions]
                if labels.min() != labels.max():
                    break
            block[i] = positions
        yield block


def _counts_in_order(block, rank):
    """Return the count of each call in each resample, with the calls in the score order that `rank` gives."""
    size, rows = block.shape
    offsets = np.arange(size)[:, None] * rows
    flat = (rank[block] + offsets).ravel()
    return np.bincount(flat, minlength=size * rows).reshape(size, rows).astype(float)


def _prepare(y, score):
    """Sort the calls by score once; return the place of each call, the group starts and the sorted labels.

    Tied scores share one group, so every resample's ROC AUC is a few sums over the groups.
    """
    order = np.argsort(score, kind="stable")
    sorted_score = score[order]
    starts = np.flatnonzero(np.r_[True, sorted_score[1:] != sorted_score[:-1]])
    rank = np.empty(len(order), dtype=np.intp)
    rank[order] = np.arange(len(order))
    return rank, starts, y[order].astype(float)


def _auc_of_counts(counts, prepared):
    """Return the ROC AUC of each resample in `counts` (calls in sorted order), with a tie counting half."""
    _, starts, labels = prepared
    positive = counts * labels
    negative = counts - positive
    positive_by_group = np.add.reduceat(positive, starts, axis=1)
    negative_by_group = np.add.reduceat(negative, starts, axis=1)
    negatives_below = np.cumsum(negative_by_group, axis=1) - negative_by_group
    pairs = (positive_by_group * (negatives_below + 0.5 * negative_by_group)).sum(axis=1)
    return pairs / (positive.sum(axis=1) * negative.sum(axis=1))


def auc_interval(y, score, n=_RESAMPLES, seed=settings.SEED):
    """Return the 2.5% and 97.5% points of the ROC AUC over `n` bootstrap resamples of the calls, as `(low, high)`."""
    y = np.asarray(y).astype(int)
    prepared = _prepare(y, np.asarray(score, dtype=float))
    values = np.concatenate(
        [_auc_of_counts(_counts_in_order(block, prepared[0]), prepared) for block in _resample_positions(y, n, seed)]
    )
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def paired_auc_interval(y, score_a, score_b, n=_RESAMPLES, seed=settings.SEED):
    """Return `(difference, low, high)`: ROC AUC of `score_a` minus that of `score_b`, with a paired interval.

    Both scores are measured on the same resamples, and the difference is taken within each resample, as in
    `lib.intervals.paired_interval`. `difference` is the full-set difference, not the mean of the resamples.
    """
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    difference = float(roc_auc_score(y, score_a) - roc_auc_score(y, score_b))
    prepared_a = _prepare(y, score_a)
    prepared_b = _prepare(y, score_b)
    values = []
    for block in _resample_positions(y, n, seed):
        counts_a = _counts_in_order(block, prepared_a[0])
        counts_b = _counts_in_order(block, prepared_b[0])
        values.append(_auc_of_counts(counts_a, prepared_a) - _auc_of_counts(counts_b, prepared_b))
    low, high = np.percentile(np.concatenate(values), [2.5, 97.5])
    return difference, float(low), float(high)


def _month_groups(y, month):
    """Return the row positions of each month, in sorted month order, checking that each month has both classes.

    The same check as `lib.intervals`: a month with one class has no within-month ROC AUC, so the error is raised here.
    """
    month = np.asarray(month)
    groups = []
    for label in np.unique(month):
        rows = np.flatnonzero(month == label)
        if y[rows].min() == y[rows].max():
            raise ValueError("a month has only one class; every month needs both subscribed and other calls")
        groups.append(rows)
    return groups


def _within_month_draws(y, groups, n, seed):
    """Return, for each month group, an (n, size) array of local positions: the within-month resamples of `lib.intervals`.

    The draws come from one generator in the order `lib.intervals` makes them (resample by resample, month by month),
    and a month's draw with one class is drawn again, so every value equals the one `within_month_interval` gives.
    """
    generator = np.random.default_rng(seed)
    draws = [np.empty((n, len(rows)), dtype=np.int32) for rows in groups]
    for i in range(n):
        for g, rows in enumerate(groups):
            size = len(rows)
            for _ in range(1000):
                draw = generator.integers(0, size, size)
                labels = y[rows][draw]
                if labels.min() != labels.max():
                    break
            else:
                raise ValueError("a month's resample kept one class; the month needs more calls of each class")
            draws[g][i] = draw
    return draws


def _within_month_values(y, score, groups, draws):
    """Return the within-month ROC AUC of `score` for each resample, each month weighted by its number of calls."""
    total = sum(len(rows) for rows in groups)
    values = np.zeros(draws[0].shape[0])
    for rows, block in zip(groups, draws):
        rank, starts, labels = _prepare(y[rows], score[rows])
        counts = _counts_in_order(block, rank)
        values += _auc_of_counts(counts, (rank, starts, labels)) * len(rows)
    return values / total


def within_month_draws(y, month, n=_RESAMPLES, seed=settings.SEED):
    """Return `(groups, draws)` for the within-month resamples of `y` by `month`, to pass to the interval functions.

    The draws depend on the labels and months only, not on a score, so one set serves every score on the same calls.
    """
    y = np.asarray(y).astype(int)
    groups = _month_groups(y, month)
    return groups, _within_month_draws(y, groups, n, seed)


def within_month_auc_interval(y, score, month, n=_RESAMPLES, seed=settings.SEED, draws=None):
    """Return `(low, high)`: the 2.5% and 97.5% points of the within-month ROC AUC, as `lib.intervals.within_month_interval`.

    Each resample draws the calls of every month inside that month, so each month keeps its size. The values equal
    `within_month_interval(y, score, month, roc_auc_by_hand, n, seed)`, computed in bulk. Pass `draws` from
    `within_month_draws` to reuse one set of resamples for several scores on the same calls.
    """
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype=float)
    groups, draws = draws if draws is not None else within_month_draws(y, month, n, seed)
    values = _within_month_values(y, score, groups, draws)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def within_month_auc_paired(y, score_a, score_b, month, n=_RESAMPLES, seed=settings.SEED, draws=None):
    """Return `(difference, low, high)`: within-month ROC AUC of `score_a` minus `score_b`, with a paired interval.

    The same within-month resamples serve both scores, and the difference is taken within each resample, as
    `lib.intervals.within_month_paired`. `difference` is the full-set difference from `lib.metrics.within_month`.
    """
    y = np.asarray(y).astype(int)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    groups, draws = draws if draws is not None else within_month_draws(y, month, n, seed)
    values = _within_month_values(y, score_a, groups, draws) - _within_month_values(y, score_b, groups, draws)
    difference = within_month(y, score_a, month, roc_auc_by_hand) - within_month(y, score_b, month, roc_auc_by_hand)
    low, high = np.percentile(values, [2.5, 97.5])
    return float(difference), float(low), float(high)


def one_column_on_values(train_values, y_train, valid_values):
    """Fit `make_hgb()` on one numeric column and return the subscription probability of each validation call."""
    model = make_hgb()
    model.fit(pd.DataFrame({"value": train_values}), y_train)
    return model.predict_proba(pd.DataFrame({"value": valid_values}))[:, 1]


def fit_encoder_on_all_rows(X_train, y_train, X_valid):
    """Return the one-column model's scores when the column was encoded from all development rows (`value` column).

    The encoding of every call was made before any split, so a validation call's label is in its own value.
    """
    return one_column_on_values(X_train["value"], y_train, X_valid["value"])


def fit_encoder_inside_fold(X_train, y_train, X_valid):
    """Return the one-column model's scores when the column was encoded from the fold's training rows only.

    The training rows are encoded from their own labels as well, in both versions; this comparison measures only
    where the encoding was fitted.
    """
    train_values = level_means(X_train["level"], y_train, X_train["level"])
    valid_values = level_means(X_train["level"], y_train, X_valid["level"])
    return one_column_on_values(train_values, y_train, valid_values)


def logistic():
    """Return the book's logistic regression, with the penalty `alpha` and the tolerance of `lib.baselines`."""
    return LogisticRegression(alpha=1.0, tol=1e-10, max_iter=1000)


def fit_scaled_on_all_rows(X_train, y_train, X_valid):
    """Return the logistic scores for columns that were already imputed and scaled with all development rows."""
    model = logistic()
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1]


def fit_pipeline_inside_fold(X_train, y_train, X_valid):
    """Return the logistic scores of a pipeline that imputes and scales the training rows of each fold only."""
    model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), logistic())
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1]


def numeric_with_missing_pdays(df):
    """Return the nine numeric honest columns with `pdays` 999 (never contacted before) set to missing.

    A median imputer has values to fill only once the sentinel is missing; the book's chapter 5 handles the sentinel
    with an indicator, and this comparison does not.
    """
    numeric = df[NUMERIC].copy()
    numeric["pdays"] = numeric["pdays"].where(numeric["pdays"] != 999)
    return numeric


def imputed_and_scaled(numeric):
    """Return `numeric` with a median imputer and a scaler both fitted on all of its rows, as a DataFrame."""
    imputer = SimpleImputer(strategy="median").fit(numeric)
    scaler = StandardScaler().fit(imputer.transform(numeric))
    return pd.DataFrame(scaler.transform(imputer.transform(numeric)), columns=list(numeric.columns))


def random_pooled(fit_predict, X, y):
    """Return the out-of-fold scores of the random 5-fold split of `y`, one per call, in row order."""
    _, pooled = fold_scores(fit_predict, X, y, random_folds(y))
    return pooled


def verdict(low, high):
    """Return 'established' when a paired interval excludes 0, and the book's phrase for no established difference when it does not."""
    return "established" if established(low, high) else "no difference that this data can show"


def one_column_report(dev, y, months, columns, planted, forward_y, forward_month, draws):
    """Score each column alone on the forward folds, and return its printed (label, text) pairs and turned-round scores.

    The raw score of each planted column also prints its interval, from the shared within-month `draws`.
    """
    lines, turned = [], {}
    for column in columns:
        pooled = forward_predictions(fit_hgb, dev[[column]], y, months)
        raw = within_month(forward_y, pooled, forward_month, roc_auc_by_hand)
        turned[column] = turned_round(raw)
        text = score(raw)
        if column in planted:
            low, high = within_month_auc_interval(forward_y, pooled, forward_month, draws=draws)
            text = f"{text} (interval {score(low)} to {score(high)})"
        lines.append((f"{column}, one-column within-month ROC AUC", text))
        lines.append((f"{column}, one-column within-month turned round", score(turned[column])))
    return lines, turned


def honest_and_planted_forward(dev, y, months, honest, planted, forward_y, forward_month, draws):
    """Return the (label, text) pairs of the forward within-month score of the honest features, then with each planted
    column added, on the same forward calls. Each planted column also gets the paired gap over the honest features.
    """
    base = forward_predictions(fit_hgb, dev[honest], y, months)
    low, high = within_month_auc_interval(forward_y, base, forward_month, draws=draws)
    lines = [
        ("honest 19, forward within-month ROC AUC", score(within_month(forward_y, base, forward_month, roc_auc_by_hand))),
        ("honest 19, forward within-month interval", f"{score(low)} to {score(high)}"),
    ]
    for column in planted:
        name = f"honest 19 plus {column}"
        pooled = forward_predictions(fit_hgb, dev[honest + [column]], y, months)
        lines.append((f"{name}, forward within-month ROC AUC",
                      score(within_month(forward_y, pooled, forward_month, roc_auc_by_hand))))
        difference, low, high = within_month_auc_paired(forward_y, pooled, base, forward_month, draws=draws)
        lines.append((f"{name}, gap over honest 19", score(difference)))
        lines.append((f"{name}, gap interval", f"{score(low)} to {score(high)}"))
    return lines


def preparation_comparisons(dev, y):
    """Return the two preparations of `fit-before-split` as (name, rows, fit on all rows, fold rows, fit inside each fold).

    The per-level mean takes its level and value from all development rows; the imputer and the scaler are fitted on
    all development rows for the first version. Each `rows` frame is what its fit function takes as input.
    """
    levels = job_education_level(dev)
    values_all = pd.DataFrame({"level": levels, "value": level_means(levels, y, levels)})
    levels_frame = pd.DataFrame({"level": levels})
    numeric = numeric_with_missing_pdays(dev)
    prepared = imputed_and_scaled(numeric)
    return (
        ("per-level mean", values_all, fit_encoder_on_all_rows, levels_frame, fit_encoder_inside_fold),
        ("median imputer and scaler", prepared, fit_scaled_on_all_rows, numeric, fit_pipeline_inside_fold),
    )


def preparation_gaps(name, X_all, fit_all, X_inside, fit_inside, y, months, forward_y, forward_month):
    """Return the (label, text) pairs for one preparation: its forward within-month and random-fold scores with the
    preparation fitted both ways, and the paired gap of each. The gaps are the scores with all rows minus inside.
    """
    forward_all = forward_predictions(fit_all, X_all, y, months)
    forward_inside = forward_predictions(fit_inside, X_inside, y, months)
    difference, low, high = within_month_auc_paired(forward_y, forward_all, forward_inside, forward_month)
    lines = [
        (f"{name}, forward folds, calls", count(len(forward_y))),
        (f"{name}, forward folds, within-month ROC AUC with all rows fitted",
         score(within_month(forward_y, forward_all, forward_month, roc_auc_by_hand))),
        (f"{name}, forward folds, within-month ROC AUC with fit inside each fold",
         score(within_month(forward_y, forward_inside, forward_month, roc_auc_by_hand))),
        (f"{name}, forward folds, gap (all rows minus inside)", score(difference)),
        (f"{name}, forward folds, gap interval", f"{score(low)} to {score(high)}"),
        (f"{name}, forward folds, verdict", verdict(low, high)),
    ]
    random_all = random_pooled(fit_all, X_all, y)
    random_inside = random_pooled(fit_inside, X_inside, y)
    difference, low, high = paired_auc_interval(y, random_all, random_inside)
    lines += [
        (f"{name}, random folds, calls", count(len(y))),
        (f"{name}, random folds, pooled ROC AUC with all rows fitted", score(roc_auc_score(y, random_all))),
        (f"{name}, random folds, pooled ROC AUC with fit inside each fold", score(roc_auc_score(y, random_inside))),
        (f"{name}, random folds, gap (all rows minus inside)", score(difference)),
        (f"{name}, random folds, gap interval", f"{score(low)} to {score(high)}"),
        (f"{name}, random folds, verdict", verdict(low, high)),
    ]
    return lines
