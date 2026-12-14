"""Target encoding by hand, for chapter 5: a level's encoding is the smoothed subscribed rate of its training calls.

`target_encode_by_hand` reproduces scikit-learn's `TargetEncoder` with `smooth="auto"` and a splitter as `cv`. Each
training call is encoded from the other folds only, so its own label never reaches its code (cross-fitting); every
other call is encoded from the whole training part. A level with no training call gets the training rate.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from lib import SEED


def _encode(codes, y, n_levels, rate):
    """Return one encoding per level from the labels `y` of the calls with `codes`, shrunk toward `rate`.

    A level's mean `m` with `n` calls and within-level sum of squares `ss` gets weight `lam = v n / (v n + ss / n)`,
    where `v` is the variance of all `y`, and the encoding is `lam m + (1 - lam) rate`. A level with no call gets `rate`.
    """
    counts = np.bincount(codes, minlength=n_levels).astype(float)
    sums = np.bincount(codes, weights=y, minlength=n_levels)
    seen = counts > 0
    means = np.zeros(n_levels)
    means[seen] = sums[seen] / counts[seen]
    squared = np.bincount(codes, weights=(y - means[codes]) ** 2, minlength=n_levels)
    variance = np.var(y)
    lam = np.zeros(n_levels)
    lam[seen] = variance * counts[seen] / (variance * counts[seen] + squared[seen] / counts[seen])
    encoding = lam * means + (1 - lam) * rate
    encoding[~seen] = rate
    return encoding


def target_encode_by_hand(values, y, train, n_splits=5, seed=SEED):
    """Return one encoding per call for the level labels `values`, with the training calls cross-fitted.

    `train` is a boolean mask of the training calls. The training calls are split into `n_splits` stratified folds,
    shuffled with `seed` (the same splitter scikit-learn takes as `cv`); each fold's calls are encoded from the other
    folds' training calls. The calls outside `train` are encoded from all the training calls. A level unseen in the
    training calls gets the training rate. Pass `values` and `y` as arrays with one entry per call.
    """
    values = np.asarray(values, dtype=object)
    y = np.asarray(y, dtype=float)
    train = np.asarray(train, dtype=bool)
    levels = pd.unique(values)
    codes = pd.Categorical(values, categories=levels).codes.astype(np.int64)
    positions = np.flatnonzero(train)
    out = np.empty(len(values))
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fit_index, held_index in splitter.split(values[positions], y[positions]):
        fit_rows = positions[fit_index]
        held_rows = positions[held_index]
        rate = y[fit_rows].mean()
        encoding = _encode(codes[fit_rows], y[fit_rows], len(levels), rate)
        out[held_rows] = encoding[codes[held_rows]]
    rate = y[positions].mean()
    encoding = _encode(codes[positions], y[positions], len(levels), rate)
    rest = np.flatnonzero(~train)
    out[rest] = encoding[codes[rest]]
    return out
