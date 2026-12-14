"""Choose a calibrator on May 2009 and report it on June 2009, a month the choice never saw.

The base model is chapter 5's final logistic regression, fitted on the 2008 calls. Each calibrator (`sigmoid`,
`isotonic`, `temperature`) is fitted on March and April and scored on May, with the uncalibrated model as a candidate.
The choice rule is stated before the numbers: the lowest Brier score is the leader; a candidate whose paired Brier
difference to the next lowest is not established ties with it, and the simplest of the tied candidates is chosen. The
chosen method is then fitted again on March to May and reported on June. Probability scores are pooled over each
month's calls, so they measure the level.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.calibration import compare_rows, save_reliability
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls

HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
X = dev[HONEST]

rows, candidates, y_test = compare_rows(X, y, months)
for label, text in rows:
    report.show(label, text)
save_reliability(candidates, y_test, "reliability-before-after")
