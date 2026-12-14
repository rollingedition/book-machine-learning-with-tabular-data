"""Check the hand-built ROC AUC against scikit-learn's `roc_auc_score` on the four scores of the scoreboard.

The rank formula and the library agree to within a floating-point rounding, so the largest difference prints as 0.000.
The pair count is the number the ROC AUC is a share of: each pair of one subscribed call and one other call.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.baselines import scoreboard
from lib.data import TARGET, load_calls, next_months_masks
from lib.metrics import roc_auc_by_hand
from sklearn.metrics import roc_auc_score

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()

subscribed = int(y.sum())
other = len(y) - subscribed
report.show("subscribed calls", report.count(subscribed))
report.show("other calls", report.count(other))
report.show("pairs (subscribed times other)", report.count(subscribed * other))

largest = 0.0
for name, score in scoreboard(train, test).items():
    by_hand = roc_auc_by_hand(y, score)
    by_library = roc_auc_score(y, score)
    largest = max(largest, abs(by_hand - by_library))
    report.show(f"{name} ROC AUC by hand", report.score(by_hand))
    report.show(f"{name} ROC AUC by library", report.score(by_library))
report.show("largest difference", report.score(largest))
# The two computations differ only by rounding in the last digits of a float, never by a rank.
assert largest < 1e-9
