"""The validation splits: forward folds by month, and the random and grouped folds used for contrast.

Every fold is defined here once. The forward folds are the book's shared choice set: fold k validates on the
development calls of one month from March to June 2009, and trains on every development call in an earlier month.
A validation month never sees itself or the months after it, which is how the model is used.

The later calls (July 2009 onward) are held out. `later_rows` gives them out only for a final claim named in
`FINAL_CLAIMS`, and each claim is scored once, in its chapter's final-claim example.
"""
from lib import SEED, settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from lib.data import later_mask
from lib.models import make_hgb

# The four validation months of the forward folds, in order: fold 1 validates on March 2009.
FORWARD_MONTHS = ["2009-03", "2009-04", "2009-05", "2009-06"]

# The names a final-claim example may use with `later_rows`, one per chapter that scores the later calls.
# A chapter adds its name here before it uses one; a name is never removed or renamed.
FINAL_CLAIMS = (
    "schemes-against-later-months",
    "winners-curse",
    "base-rate-shift",
    "importance-later-months",
    "tabicl-same-rows",
)


def forward_folds(months, valid_months):
    """Return one `(train_index, valid_index)` pair per validation month, as arrays of positions.

    `months` holds the `call_month` of each row of the development frame, in its row order. For each month in
    `valid_months`, the validation positions are the rows of that month, and the training positions are every row
    in an earlier month (string order, so "2008-12" is earlier than "2009-03"). The positions index the development
    frame, so `X.iloc[train_index]` selects the training rows.
    """
    months = np.asarray(months)
    folds = []
    for valid_month in valid_months:
        valid_index = np.flatnonzero(months == valid_month)
        train_index = np.flatnonzero(months < valid_month)
        folds.append((train_index, valid_index))
    return folds


def forward_predictions(fit_predict, X, y, months):
    """Return the pooled forward predictions, one per call from March to June 2009, in row order.

    For each fold of `forward_folds(months, FORWARD_MONTHS)`, `fit_predict(X_train, y_train, X_valid)` is called
    once. It must fit a fresh model on the training rows and return one score per validation row, as a 1-D array.
    The scores of all folds are then put back into row order, so the result lines up with the development rows
    whose month is in `FORWARD_MONTHS`, in their file order. That is the pooled set of 9,249 calls.
    `forward_months` gives the month of each of these rows.
    `X` is a DataFrame; `y` is any 1-D array-like of labels aligned with its rows.
    """
    y = np.asarray(y)
    positions = []
    scores = []
    for train_index, valid_index in forward_folds(months, FORWARD_MONTHS):
        fold_scores = fit_predict(X.iloc[train_index], y[train_index], X.iloc[valid_index])
        positions.append(valid_index)
        scores.append(np.asarray(fold_scores))
    positions = np.concatenate(positions)
    scores = np.concatenate(scores)
    # The folds are in month order, not row order. A stable sort on the row positions puts each score back on its row.
    order = np.argsort(positions, kind="stable")
    return scores[order]


def forward_months(months):
    """Return the month label of each pooled forward row, in the order `forward_predictions` returns its scores.

    `months` is the `call_month` of each row of the development frame, the same array given to
    `forward_predictions`. The result keeps the rows whose month is in `FORWARD_MONTHS`, in file order, so it lines up
    with the scores. The labels for the same rows are `np.asarray(y)[np.isin(months, FORWARD_MONTHS)]`.
    """
    months = np.asarray(months)
    return months[np.isin(months, FORWARD_MONTHS)]

def random_folds(y, seed=SEED):
    """Return the five stratified random folds of the development calls, as `(train, valid)` position pairs.

    `StratifiedKFold(5, shuffle=True, random_state=seed)`: each fold keeps the subscription rate of `y`, and the rows
    are shuffled before the folds are cut. `seed` is `SEED` unless a caller asks otherwise.
    """
    labels = np.asarray(y)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def grouped_folds(months):
    """Return five folds that keep each `call_month` whole, as `(train, valid)` position pairs.

    `GroupKFold(5)` with the month as the group: a validation fold holds whole months, but the months are not in
    forward order, so the training rows can come from months after the validation rows.
    """
    labels = np.asarray(months)
    splitter = GroupKFold(n_splits=5)
    return list(splitter.split(np.zeros(len(labels)), groups=labels))


def later_rows(df, claim):
    """Return the later calls of `df`, for the final-claim example named by `claim`.

    `claim` must be one of `FINAL_CLAIMS`; any other name raises an error. The function is the only way the book
    reads the later calls for a score, and the claim's name shows in the example that calls it. Only the chapter's
    final-claim example may call it.
    """
    if claim not in FINAL_CLAIMS:
        raise ValueError(f"{claim!r} is not a final claim; add it to FINAL_CLAIMS first")
    return df[later_mask(df)]


def fit_hgb(X_train, y_train, X_valid):
    """Fit a fresh `make_hgb()` on the training rows and return the subscription probability of each validation row.

    This is the model of chapter 3's examples, and the `fit_predict` that `forward_predictions` and `fold_scores` call.
    """
    model = make_hgb()
    model.fit(X_train, y_train)
    return model.predict_proba(X_valid)[:, 1]


def fold_scores(fit_predict, X, y, folds):
    """Return `(scores, pooled)` for a list of `(train, valid)` position pairs, such as a splitter's output.

    `scores` holds the ROC AUC of each fold's validation rows, in fold order. `pooled` has one entry per row of `X`: the
    prediction of the fold that validates the row, and NaN for a row no fold validates (`TimeSeriesSplit` leaves the
    first block of rows unvalidated). The pooled ROC AUC of a scheme is taken over the rows that are not NaN.
    """
    y = np.asarray(y)
    pooled = np.full(len(y), np.nan)
    scores = []
    for train_index, valid_index in folds:
        predicted = fit_predict(X.iloc[train_index], y[train_index], X.iloc[valid_index])
        pooled[valid_index] = predicted
        scores.append(roc_auc_score(y[valid_index], predicted))
    return np.array(scores), pooled
