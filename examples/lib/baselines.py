"""The baseline scores of chapter 2: a constant, a one-column rule and a three-column logistic regression.

Each function takes the training calls and the validation calls of one split (DataFrames from `lib.data`) and returns
one score per validation call, in row order. The training rows are the only rows any function reads for its values:
the rates, the means and the standard deviations, and the coefficients all come from them. Scores are not rounded.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
from lib.data import CATEGORICAL, NUMERIC, TARGET
from lib.models import make_hgb
import numpy as np
from sklearn.linear_model import LogisticRegression

# The three numeric columns the logistic baseline reads. Chapter 5 gives the linear model every column.
BASELINE_COLUMNS = ("age", "campaign", "previous")


def constant_rule(train, valid):
    """Return the training base rate for every validation call: a score that ranks nothing.

    Its ROC AUC is 0.5 whatever the labels are, because every pair of calls is tied.
    """
    rate = float(train[TARGET].mean())
    return np.full(len(valid), rate)


def one_column_rule(train, valid, column):
    """Return each validation call's score: the subscribed rate of its level of `column`, in the training calls.

    A level that the training calls never saw gets the training base rate, so every validation call has a score.
    Calls with the same level share one score, so the rule ties them.
    """
    rates = train.groupby(column, observed=True)[TARGET].mean()
    base = float(train[TARGET].mean())
    # `map` returns missing values for a level with no training call; `fillna` gives those the base rate.
    scores = valid[column].map(rates).astype(float).fillna(base)
    return scores.to_numpy()


def standardise(values):
    """Return `(mean, scale)` of each column of `values`, with the population standard deviation.

    The standard deviation divides by the number of rows, not by one less, as scikit-learn's `StandardScaler` does.
    The mean and scale come from the training rows only, and the validation rows are scaled with them.
    """
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    return mean, scale


def logistic_baseline(train, valid, columns=BASELINE_COLUMNS, alpha=1.0):
    """Return the predicted subscribed probability of each validation call from a logistic regression.

    The numeric `columns` are standardised with the training rows' mean and standard deviation, then a logistic
    regression with penalty `alpha` is fitted on the training rows. `alpha` is the penalty chapter 5 explains; the
    tolerance and iteration limit make the fit converge the same way on every machine.
    """
    train_values = train[list(columns)].to_numpy(dtype=float)
    valid_values = valid[list(columns)].to_numpy(dtype=float)
    mean, scale = standardise(train_values)
    model = LogisticRegression(alpha=alpha, tol=1e-10, max_iter=1000)
    model.fit((train_values - mean) / scale, train[TARGET].to_numpy())
    return model.predict_proba((valid_values - mean) / scale)[:, 1]


def first_model_probabilities(train, valid):
    """Return the predicted subscribed probability of each validation call from chapter 1's model.

    The model is `make_hgb()` on the 19 honest features (the numeric and the categorical columns of `lib.data`),
    with the book's settings. Only the training rows are used to fit it.
    """
    features = list(NUMERIC) + list(CATEGORICAL)
    model = make_hgb()
    model.fit(train[features], train[TARGET])
    return model.predict_proba(valid[features])[:, 1]


def scoreboard(train, valid):
    """Return the four scores of the scoreboard on `valid`, as a dict in the order the chapter shows them.

    The keys are `constant`, `poutcome rule`, `logistic baseline` and `chapter 1 model`. Every value is one score per
    validation call, in row order.
    """
    return {
        "constant": constant_rule(train, valid),
        "poutcome rule": one_column_rule(train, valid, "poutcome"),
        "logistic baseline": logistic_baseline(train, valid),
        "chapter 1 model": first_model_probabilities(train, valid),
    }
