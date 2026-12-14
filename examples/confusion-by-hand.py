"""Count the calls the logistic baseline makes at two thresholds, and the precision and recall they give.

At the threshold of 0.5 the baseline makes no call at all: its highest probability is below 0.5, so precision has no
value. The threshold of 0.05 is the first one in this example that makes calls, and shows the counts and the
precision and recall they give.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.baselines import logistic_baseline
from lib.data import TARGET, load_calls, next_months_masks
from lib.metrics import confusion_counts, precision_recall

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()
p = logistic_baseline(train, test)

report.show("highest probability", report.rate(p.max()))
for threshold in (0.5, 0.05):
    # A call is made when its probability reaches the threshold, so a probability equal to it is a call.
    made = (p >= threshold).astype(int)
    tp, fp, fn, tn = confusion_counts(y, made)
    label = f"threshold {threshold:.2f}"
    report.show(f"{label} true positives", report.count(tp))
    report.show(f"{label} false positives", report.count(fp))
    report.show(f"{label} false negatives", report.count(fn))
    report.show(f"{label} true negatives", report.count(tn))
    report.show(f"{label} calls made", report.count(tp + fp))
    if tp + fp == 0:
        # With no call made, precision_recall raises an error, because precision would divide by zero.
        assert tp == 0 and fp == 0
        report.show(f"{label} precision", "undefined (no call made)")
        report.show(f"{label} recall", report.rate(tp / (tp + fn)))
    else:
        precision, recall = precision_recall(y, made)
        report.show(f"{label} precision", report.rate(precision))
        report.show(f"{label} recall", report.rate(recall))
