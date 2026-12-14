"""Compare chapter 1's model with the logistic baseline on the same resampled calls, in ROC AUC.

Both models are scored on each bootstrap resample of the next-months test calls, and the difference is taken inside
each resample. The paired interval for that difference is narrower than the interval for the same difference with each
model resampled on its own, as far as the two models' scores rise and fall together across resamples. The verdict is
"established" only when the paired interval excludes zero.
"""
from lib import settings, report  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib.baselines import first_model_probabilities, logistic_baseline, one_column_rule
from lib.data import TARGET, load_calls, next_months_masks
from lib.intervals import established, independent_interval, paired_interval
from lib.metrics import roc_auc_by_hand

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()
model = first_model_probabilities(train, test)
baseline = logistic_baseline(train, test)
# The one-column rule is the strongest of the cheap baselines on this test, so the model is compared with it too.
rule = one_column_rule(train, test, "poutcome")

report.show("chapter 1 model ROC AUC", report.score(roc_auc_by_hand(y, model)))
report.show("logistic baseline ROC AUC", report.score(roc_auc_by_hand(y, baseline)))
report.show("poutcome rule ROC AUC", report.score(roc_auc_by_hand(y, rule)))
for other_name, other in (("logistic baseline", baseline), ("poutcome rule", rule)):
    difference, low, high = paired_interval(y, model, other, roc_auc_by_hand)
    if other_name == "logistic baseline":
        logistic_low, logistic_high = low, high
    report.show(
        f"difference, chapter 1 model minus {other_name}",
        f"{report.score(difference)} (95% interval {report.score(low)} to {report.score(high)}; "
        f"{report.count(len(y))} calls)",
    )
    if established(low, high):
        report.show(f"verdict against {other_name}", "established: the paired interval excludes 0")
    else:
        report.show(
            f"verdict against {other_name}",
            "no difference that this data can show: the paired interval includes 0",
        )
# For contrast: each model's calls resampled on their own, so no resample is shared by the two scores.
difference, low, high = independent_interval(y, model, baseline, roc_auc_by_hand)
assert established(low, high)
report.show(
    "difference, chapter 1 model minus logistic baseline, resampled independently",
    f"{report.score(difference)} (95% interval {report.score(low)} to {report.score(high)}; "
    f"{report.count(len(y))} calls)",
)
report.show("interval width against logistic baseline, paired", report.score(logistic_high - logistic_low))
report.show("interval width against logistic baseline, resampled independently", report.score(high - low))
