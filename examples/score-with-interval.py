"""Put a 95 per cent bootstrap interval beside the ROC AUC of chapter 1's model and of the logistic baseline.

The interval resamples the next-months test calls with replacement 2,000 times, and takes the middle 95 per cent of
the ROC AUC over the resamples. Each line gives the score on the full set, its interval and the count of calls.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.baselines import first_model_probabilities, logistic_baseline
from lib.data import TARGET, load_calls, next_months_masks
from lib.intervals import bootstrap_interval
from lib.metrics import roc_auc_by_hand

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()

models = {
    "chapter 1 model": first_model_probabilities(train, test),
    "logistic baseline": logistic_baseline(train, test),
}
for name, score in models.items():
    estimate = roc_auc_by_hand(y, score)
    low, high = bootstrap_interval(y, score, roc_auc_by_hand)
    report.show(
        f"{name} ROC AUC",
        f"{report.score(estimate)} (95% interval {report.score(low)} to {report.score(high)}; "
        f"{report.count(len(y))} calls)",
    )
