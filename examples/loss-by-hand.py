"""Check the hand-built average precision, log loss and Brier score against scikit-learn, for two models.

The logistic baseline and chapter 1's model are scored on the same next-months test calls. The hand versions clip
the probabilities at float64 machine epsilon, as scikit-learn does, so the two agree to rounding. The largest
difference per metric is printed, and it prints as 0.000 for each.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.baselines import first_model_probabilities, logistic_baseline
from lib.data import TARGET, load_calls, next_months_masks
from lib.metrics import average_precision_by_hand, brier_by_hand, log_loss_by_hand
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()

models = {
    "logistic baseline": logistic_baseline(train, test),
    "chapter 1 model": first_model_probabilities(train, test),
}
largest = {"average precision": 0.0, "log loss": 0.0, "Brier score": 0.0}
for name, p in models.items():
    # scikit-learn takes the probabilities as `y_proba`; `y_pred` is deprecated.
    pairs = {
        "average precision": (average_precision_by_hand(y, p), average_precision_score(y, p)),
        "log loss": (log_loss_by_hand(y, p), log_loss(y, y_proba=p)),
        "Brier score": (brier_by_hand(y, p), brier_score_loss(y, y_proba=p)),
    }
    for metric, (by_hand, by_library) in pairs.items():
        largest[metric] = max(largest[metric], abs(by_hand - by_library))
        report.show(f"{name} {metric} by hand", report.score(by_hand))
        report.show(f"{name} {metric} by library", report.score(by_library))
for metric, difference in largest.items():
    report.show(f"largest difference {metric}", report.score(difference))
    assert difference < 1e-9
