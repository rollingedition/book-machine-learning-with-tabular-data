"""Column preparation for chapter 5: what each column becomes before a model reads it.

Each function takes a DataFrame from `lib.data.load_calls()` and returns a new DataFrame; none changes its input.
`unknown_as_missing` and `sentinel_as_missing` are the book's two measured treatments of codes that stand for something
else. `onehot_scaled_pipeline` is the logistic regression of chapter 5 as one estimator, so every column is fitted
inside each training fold. `ordinal_codes` and `onehot_by_hand` are the two encodings written out in numpy.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from lib.linear import make_logistic

# Number of knots of the age spline in `onehot_scaled_pipeline`; the spline has `n_knots + 1` columns at degree 3 (TB-19).
SPLINE_KNOTS = 5


def native_frame(df, cols):
    """Return the columns `cols` of `df` as they are loaded: categories stay `category`, nothing is recoded."""
    return df[list(cols)].copy()


def unknown_as_missing(df, cols):
    """Return `df` with the level `unknown` replaced by a missing value in each of `cols`.

    A `category` column loses the `unknown` category, so its calls become missing and the category dtype stays. A
    column of text has the string `unknown` replaced by a missing value. Other columns are unchanged.
    """
    out = df.copy()
    for col in cols:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            if "unknown" in out[col].cat.categories:
                out[col] = out[col].cat.remove_categories(["unknown"])
        else:
            out[col] = out[col].where(out[col] != "unknown")
    return out


def sentinel_as_missing(df, col="pdays", sentinel=999, indicator=True):
    """Return `df` with the sentinel value in `col` replaced by a missing value, and an indicator column added.

    The indicator is `{col}_was_{sentinel}`, one for a call whose sentinel was replaced and zero otherwise. With
    `indicator=False` only the replacement is made. The missing values are filled later, inside the model's pipeline.
    """
    out = df.copy()
    flagged = out[col] == sentinel
    out[col] = out[col].where(~flagged).astype(float)
    if indicator:
        out[f"{col}_was_{sentinel}"] = flagged.astype(int)
    return out


def job_by_education(df):
    """Return one text level per call: the job and the education joined by `|`, for example `admin.|university.degree`."""
    return (df["job"].astype(str) + "|" + df["education"].astype(str)).rename("job_by_education")


def ordinal_codes(df, cols):
    """Return a DataFrame of one whole-number code per call for each categorical column in `cols`.

    The code of a level is its position in the column's category list, which is sorted, so `admin.` is 0 and
    `unknown` is the last code. Nothing is fitted, so no training rows are needed.
    """
    out = pd.DataFrame(index=df.index)
    for col in cols:
        out[col] = df[col].cat.codes.astype(float)
    return out


def onehot_by_hand(values, levels):
    """Return a 0/1 matrix with one column per level in `levels`, in that order; an unlisted level gives an all-zero row."""
    values = np.asarray(values, dtype=object)
    return np.column_stack([(values == level).astype(float) for level in levels])


def onehot_scaled_pipeline(numeric, categorical, alpha, spline_column=None):
    """Return an unfitted pipeline: numeric columns scaled, categories one-hot, then the logistic regression at `alpha`.

    The numeric columns are imputed with their median (a no-op unless a column has missing values, as after
    `sentinel_as_missing`) and scaled. `spline_column`, if given, is one numeric column replaced by a cubic B-spline
    basis of `SPLINE_KNOTS` knots, with quantile knots. An unseen category gives an all-zero one-hot row. Every
    transformer is fitted on the rows the pipeline is fitted on, so the scaling and the levels come from the training
    folds only.
    """
    scaled = [col for col in numeric if col != spline_column]
    parts = [
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), scaled),
    ]
    if spline_column is not None:
        spline = SplineTransformer(n_knots=SPLINE_KNOTS, degree=3, knots="quantile", include_bias=False)
        parts.append(("spline", Pipeline([("impute", SimpleImputer(strategy="median")), ("basis", spline)]),
                      [spline_column]))
    parts.append(("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(categorical)))
    return Pipeline([("columns", ColumnTransformer(parts)), ("logistic", make_logistic(alpha))])
