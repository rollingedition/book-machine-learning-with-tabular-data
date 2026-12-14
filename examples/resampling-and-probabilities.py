"""Compare three ways of meeting a rare label on the forward folds: plain, class weights, and synthetic subscribers.

The base model is chapter 5's final logistic regression. Its variants are: `class_weight="balanced"` on the same
logistic regression; and SMOTENC, which adds synthetic subscribers to each training fold (with the categories coded as
whole numbers and then one-hot encoded, as in chapter 5) before the same logistic regression. Resampling happens only
inside the training folds. The probabilities are scored by their level (the mean prediction against the observed rate,
pooled); the ranking is scored within each forward month, with its paired difference against the plain model.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.calibration import balanced_logistic, smote_pipeline
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import ordinal_codes
from lib.linear import forward_rows, forward_scores, make_final_logistic, print_difference, print_score

HONEST = list(NUMERIC) + list(CATEGORICAL)
df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
X = dev[HONEST]
codes = dev[list(NUMERIC)].join(ordinal_codes(dev, CATEGORICAL))
y_fwd, _ = forward_rows(y, months)
report.show("observed rate, forward calls", report.rate(y_fwd.mean()))

plain = forward_scores(make_final_logistic, X, y, months)
balanced = forward_scores(balanced_logistic, X, y, months)
smote = forward_scores(lambda: smote_pipeline(sampling_strategy=0.5), codes, y, months)
for label, scores in (("plain", plain), ("class_weight balanced", balanced), ("SMOTENC, sampling_strategy 0.5", smote)):
    report.show(f"{label}, mean predicted probability, forward calls", report.rate(scores.mean()))
    print_score(f"{label}, within-month forward ROC AUC", y, months, scores)
print_difference("class_weight balanced minus plain", y, months, balanced, plain)
print_difference("SMOTENC minus plain", y, months, smote, plain)
