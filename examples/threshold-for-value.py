"""Compare the threshold the value rule implies with the thresholds the calibration month's value supports.

A call is worth 8 units if the client subscribes, and costs 1 unit whether or not it does, so it pays when its
probability is above 1/8 = 0.125. That rule assumes calibrated probabilities. The May probabilities are the forward
fold for May: a model fitted on every call before May and scored on May. A threshold tuner fitted on the same calls
before May searches the same grid and gives its threshold for May. The grid best on May itself is in-sample, and a
separate comparison fits the tuner on May's own calls by shuffled folds. Values are in illustrative units.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.calibration import threshold_rows
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls

HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
X = dev[HONEST]

for label, text in threshold_rows(X, y, months):
    report.show(label, text)
