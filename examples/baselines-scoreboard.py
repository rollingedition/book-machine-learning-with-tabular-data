"""Score a constant, a one-column rule, a logistic baseline and chapter 1's model on the next-months test.

Every row is scored on the same calls: the March to June 2009 calls, scored by models trained on the 2008 calls. The
printed ROC AUC and average precision are the two numbers the rest of the chapter checks and measures.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.baselines import scoreboard
from lib.data import TARGET, load_calls, next_months_masks
from lib.metrics import average_precision_by_hand, roc_auc_by_hand

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()
base_rate = float(y.mean())
report.show("test calls", report.count(len(test)))
report.show("test base rate", report.rate(base_rate))

for name, score in scoreboard(train, test).items():
    report.show(f"{name} ROC AUC", report.score(roc_auc_by_hand(y, score)))
    report.show(f"{name} average precision", report.score(average_precision_by_hand(y, score)))
    if name == "constant":
        # A constant score ranks nothing, and its average precision is the share of subscribed calls, the base rate.
        assert abs(average_precision_by_hand(y, score) - base_rate) < 1e-9
