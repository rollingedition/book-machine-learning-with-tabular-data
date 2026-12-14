"""Read every tree row of the library comparison against the final logistic regression, on the same forward folds.

The rows are the three libraries with the categories as native categories, and HistGradientBoostingClassifier on the
categories as ordinal codes, with its default settings and with one declared smaller setting: smaller trees, more
rounds, larger leaves. The smaller setting is named here as declared, not searched; chapter 7 searches. The reference
row is chapter 5's final logistic regression. A second logistic regression, at the library's default penalty of 1.0,
is printed beside it; that penalty was not chosen on these calls. The native-category rows are printed with their
intervals by `libraries-on-forward-folds`, so here they are only read against the logistic regression. Every tree row is
read by the within-month paired difference, logistic minus tree, on `settings.BOOTSTRAP` resamples.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)

from lib import report
from lib.data import TARGET, development_mask, load_calls
from lib.metrics import average_precision_by_hand, roc_auc_by_hand
from lib.trees import DEFAULT, NATIVE, REFERENCE, SMALLER, tree_row_scores, within_difference_lines, within_score_line

N = settings.BOOTSTRAP

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
scores = tree_row_scores(dev, y, months)

report.show("bootstrap resamples per interval", report.count(N))
for name in scores:
    if name not in NATIVE:
        within_score_line(f"{name}, within-month ROC AUC on the forward folds", y, months, scores[name],
                          roc_auc_by_hand, n=N)
        within_score_line(f"{name}, within-month average precision on the forward folds", y, months, scores[name],
                          average_precision_by_hand, n=N)

pairs = [(f"difference, logistic regression minus {name}", REFERENCE, name)
         for name in scores if name not in (REFERENCE, DEFAULT)]
pairs.append((f"difference, logistic regression, alpha 1.0, minus {SMALLER}", DEFAULT, SMALLER))
within_difference_lines(y, months, scores, pairs, roc_auc_by_hand, n=N)
