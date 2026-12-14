"""Fit chapter 2's three-column logistic regression by gradient descent in numpy, and match scikit-learn's coefficients.

The columns are standardised with the 2008 calls only, then the coefficients are found by 100 full-batch steps of size
`1 / L` (`step_size`). The same training calls fitted by `LogisticRegression` give the same coefficients to three
decimals; the largest difference is printed. The coefficients are on standardised columns, so they are not odds ratios
per year or per call until chapter 5's odds-ratio example converts them.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np
from sklearn.linear_model import LogisticRegression

from lib import report
from lib.baselines import BASELINE_COLUMNS
from lib.data import TARGET, load_calls, next_months_masks
from lib.linear import logistic_gd, standardise_fit, step_size

STEPS = 100  # the steps at which the descent matches scikit-learn to three decimals (TB-17)

df = load_calls()
train_mask, _ = next_months_masks(df)
train = df[train_mask]
X = train[list(BASELINE_COLUMNS)].to_numpy(dtype=float)
y = train[TARGET].to_numpy()

# The mean and scale come from the 2008 calls only, and the same two arrays would scale any later call.
mean, scale = standardise_fit(X)
Z = (X - mean) / scale
lr = step_size(Z, alpha=1.0)
report.show("training calls", report.count(len(y)))
report.show("steps", str(STEPS))

hand = logistic_gd(Z, y, lr, STEPS, alpha=1.0)

# The same objective in scikit-learn: alpha=1.0 is its old C=1.0, and a tight tolerance keeps the two fits equal.
library = LogisticRegression(alpha=1.0, tol=1e-10, max_iter=1000).fit(Z, y)
library_coef = np.r_[library.intercept_, library.coef_[0]]

names = ["intercept"] + list(BASELINE_COLUMNS)
for name, mine, theirs in zip(names, hand, library_coef):
    report.show(f"{name}, by hand (standardised)", report.score(mine))
    report.show(f"{name}, LogisticRegression", report.score(theirs))

largest = float(np.max(np.abs(hand - library_coef)))
report.show("largest difference between the two", report.score(largest))
assert largest < 5e-4, "gradient descent did not match LogisticRegression to three decimals"
