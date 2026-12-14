"""The calls data: loading it, the column groups, and the period masks every chapter uses.

The file is `examples/data/calls.parquet` (its card is `examples/data/README.md`). It holds 41,188 calls in the order
the source gives them. Two periods are used throughout the book:

- development calls, May 2008 to June 2009 (36,939 calls): every choice is made on these;
- later calls, July 2009 to November 2010 (4,249 calls): held out, and scored once per chapter (see `splits.py`).

Month names are the `call_month` strings, `"YYYY-MM"`. They compare correctly as text, so `"2009-03" < "2009-04"`.
"""
from pathlib import Path

from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import pandas as pd

# The file sits beside this package's parent, in examples/data/. Found from this module's own location, so an
# example run from any folder (or from a scratch copy of the book) reads the same file.
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "calls.parquet"

TARGET = "subscribed"
DURATION = "duration"
MONTH = "call_month"

# The 19 honest features: known before the call is placed, or at the call from the calendar.
NUMERIC = [
    "age",
    "campaign",
    "pdays",
    "previous",
    "emp_var_rate",
    "cons_price_idx",
    "cons_conf_idx",
    "euribor3m",
    "nr_employed",
]
CATEGORICAL = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "poutcome",
]

# The five economic columns. The file gives one value per period for four of them; the book assumes the team had
# those values at the call.
ECONOMIC = ["emp_var_rate", "cons_price_idx", "cons_conf_idx", "euribor3m", "nr_employed"]

# The three planted columns, labelled as planted wherever they are used. Only chapter 4 looks at them.
PLANTED = ["planted_followup_code", "planted_account_opened_30d", "planted_export_batch"]

# The first month of the later calls, and the last month of the development calls.
LAST_DEVELOPMENT_MONTH = "2009-06"
FIRST_LATER_MONTH = "2009-07"

# The next-months check trains on the 2008 calls and tests on March to June 2009.
NEXT_MONTHS_TEST_START = "2009-03"


def load_calls():
    """Read `calls.parquet` and return it as a DataFrame, rows in file order.

    Categorical columns come back with the `category` dtype, so scikit-learn's `categorical_features="from_dtype"`
    can use them directly. The number of rows and columns is not checked here: chapter 1's `load-calls` example
    prints both.
    """
    return pd.read_parquet(DATA_PATH)


def development_mask(df):
    """Return a boolean array, True for the development calls (`call_month` up to June 2009)."""
    return (df[MONTH] <= LAST_DEVELOPMENT_MONTH).to_numpy()


def later_mask(df):
    """Return a boolean array, True for the later calls (`call_month` from July 2009).

    This is a description of the rows. Scoring them is not allowed except through `splits.later_rows`, which
    checks the claim being made.
    """
    return (df[MONTH] >= FIRST_LATER_MONTH).to_numpy()


def next_months_masks(df):
    """Return `(train, test)` boolean arrays for the next-months check.

    The train rows are the development calls before March 2009, which are the 2008 calls: 27,690 rows. The test
    rows are the development calls from March to June 2009: 9,249 rows. Later calls are in neither.
    """
    development = development_mask(df)
    months = df[MONTH]
    train = development & (months < NEXT_MONTHS_TEST_START).to_numpy()
    test = development & (months >= NEXT_MONTHS_TEST_START).to_numpy()
    return train, test


def reconstruct_years(month_numbers):
    """Return the year of each row, from the calendar month numbers in file order.

    The file has no year. The rows are in date order from May 2008, so the year starts at 2008 and goes up by one
    at each row whose month number is lower than the one before it (a fall from December to January, for example).
    `month_numbers` are the integers 1 to 12, in file order. Turn the month names into numbers before calling this.
    """
    years = []
    year = 2008
    previous = None
    for month_number in month_numbers:
        # A month number lower than the one before means the calendar has wrapped into a new year.
        if previous is not None and month_number < previous:
            year += 1
        years.append(year)
        previous = month_number
    return years
