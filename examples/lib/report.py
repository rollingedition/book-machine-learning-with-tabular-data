"""Formats for printed values, so every example prints a number the same way.

The rules: scores, rates and probabilities have three decimals and are proportions,
never percentages; counts have thousands separators. An example prints every number through these functions, and
the prose quotes the printed text.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)


def score(x):
    """Return a score (ROC AUC, average precision, log loss, Brier) as a string with three decimals."""
    return f"{x:.3f}"


def rate(x):
    """Return a rate or probability as a string with three decimals, for example 0.147 and never 14.7%."""
    return f"{x:.3f}"


def count(n):
    """Return a count as a string with thousands separators, for example 36,939."""
    return f"{n:,}"


def show(label, value):
    """Print `label: value` on one line.

    `value` must already be a string from `score`, `rate` or `count`, so a number never reaches the output in another
    format. A plain number raises an error instead of printing its Python form.
    """
    if not isinstance(value, str):
        raise TypeError(f"show() needs a string from score(), rate() or count(), not {type(value).__name__}")
    print(f"{label}: {value}")
