"""Fit the model on the 2008 calls, calibrate it on March to June 2009, and score the later calls, before and after.

This is the chapter's final claim: its later calls are July 2009 to November 2010, scored once. The base model is
chapter 5's final logistic regression fitted on the 2008 calls only. The calibrator is `isotonic`, the method
`calibrators-compared` chose, fitted on the forward months' calls, which all come before the later calls. The
probability scores are pooled over the calls they cover; the ranking score is the within-month ROC AUC, as elsewhere.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np

from lib import report, splits
from lib.calibration import calibrate, calibration_month_rows, later_call_rows
from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.linear import make_final_logistic

CALIBRATOR = "isotonic"  # the method `calibrators-compared` chose by its rule
HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
X = dev[HONEST]

base = make_final_logistic().fit(X[months < "2009-01"], y[months < "2009-01"])
forward = np.isin(months, splits.FORWARD_MONTHS)
calibrator = calibrate(base, X[forward], y[forward], CALIBRATOR)
report.show("calls the base model trained on (2008)", report.count((months < "2009-01").sum()))
report.show("calls the calibrator was fitted on (2009-03 to 2009-06)", report.count(forward.sum()))
# The calibrator was fitted on these months, so their after values are in-sample.
for label, text in calibration_month_rows(base, calibrator, X, y, months, splits.FORWARD_MONTHS):
    report.show(label, text)

later = splits.later_rows(df, "base-rate-shift")  # July 2009 to November 2010, scored once
for label, text in later_call_rows(base, calibrator, later[HONEST], later[TARGET].to_numpy(),
                                   later[MONTH].to_numpy(), X[forward]):
    report.show(label, text)
