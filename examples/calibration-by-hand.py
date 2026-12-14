"""Bin the carried model's forward probabilities and compare each bin's mean prediction with the rate that subscribed.

The carried model is chapter 5's final logistic regression, fitted on each forward fold's earlier months. Its forward
predictions are pooled over the 9,249 calls from March to June 2009, and the probability scores are pooled too: they
measure the level of the probabilities, not the order inside a month. Each bin groups the calls whose probability
falls in one tenth of the range; a calibrated model has a mean prediction close to the observed rate in every bin.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.calibration import bins_by_hand
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.linear import forward_rows, forward_scores, make_final_logistic
from lib.metrics import brier_by_hand, log_loss_by_hand

HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()

pooled = forward_scores(make_final_logistic, dev[HONEST], y, months)
y_fwd, _ = forward_rows(y, months)

report.show("forward calls, pooled over the four months", report.count(len(y_fwd)))
report.show("observed rate, forward calls", report.rate(y_fwd.mean()))
report.show("mean predicted probability, forward calls", report.rate(pooled.mean()))
report.show("log loss, pooled forward calls", report.score(log_loss_by_hand(y_fwd, pooled)))
report.show("Brier score, pooled forward calls", report.score(brier_by_hand(y_fwd, pooled)))
for lower, upper, calls, mean_pred, observed in bins_by_hand(pooled, y_fwd):
    report.show(f"bin {lower:.1f} to {upper:.1f}",
                f"{report.count(calls)} calls; mean predicted {report.rate(mean_pred)}; "
                f"observed {report.rate(observed)}")

# The bins that hold calls, in order: the first is the lowest range of probabilities, the second the next tenth.
lowest, middle = bins_by_hand(pooled, y_fwd)[:2]
report.show("calls with probability below 0.1", report.count(lowest[2]))
report.show("mean predicted, probability below 0.1", report.rate(lowest[3]))
report.show("observed rate, probability below 0.1", report.rate(lowest[4]))
report.show("calls with probability from 0.1 to 0.2", report.count(middle[2]))
report.show("mean predicted, probability from 0.1 to 0.2", report.rate(middle[3]))
report.show("observed rate, probability from 0.1 to 0.2", report.rate(middle[4]))
