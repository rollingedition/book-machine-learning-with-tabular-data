"""The models the book's examples fit, built with the settings of `lib/settings.py`.

Each factory returns an unfitted estimator. Chapters add their own factories and entries to `MODELS`; a factory is
never changed after an earlier chapter has used it.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
from sklearn.ensemble import HistGradientBoostingClassifier


def make_hgb(**overrides):
    """Return an unfitted HistGradientBoostingClassifier with the book's settings.

    The settings are `settings.HGB`: a fixed random state, early stopping off, and categories taken from the column
    dtype, so the `category` columns of `load_calls()` are used as categories. Keyword arguments replace any of
    them, for example `make_hgb(max_iter=200)`. Chapter 1 uses the defaults.
    """
    params = {**settings.HGB, **overrides}
    return HistGradientBoostingClassifier(**params)


# Every model the book names, by a short name. Iterate over it with `sorted(MODELS)` so the order is fixed.
MODELS = {
    "hist-gradient-boosting": make_hgb,
}
