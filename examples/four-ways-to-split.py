"""Score the same model under four ways of splitting the development calls, with one summary for all four.

The model is `make_hgb()` on the 19 honest features. Each scheme is summarised by its within-fold ROC AUC: the ROC AUC
inside each validation fold, averaged with weights equal to the calls in each fold. For forward folds each fold is one
month, so that is the within-month score. The pooled forward ROC AUC is printed last, as a line that shows why the book
does not use it. The interval is printed for the forward score only. The four schemes fit 18 models: 5, 5, 4 and 4.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
from sklearn.metrics import roc_auc_score

from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.report import count, score, show
from lib.schemes import boundary_lines, fold_numbers, schemes, within_fold_interval, within_fold_roc_auc
from lib.splits import fit_hgb, fold_scores

FEATURES = NUMERIC + CATEGORICAL  # the 19 honest features

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
X = dev[FEATURES]
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()

for name, folds in schemes(X, y, months).items():
    fold_roc, pooled = fold_scores(fit_hgb, X, y, folds)
    numbers = fold_numbers(folds, len(y))
    show(f"{name} folds", count(len(fold_roc)))
    show(f"{name} calls validated", count(int((numbers >= 0).sum())))
    show(f"{name} within-fold ROC AUC", score(within_fold_roc_auc(y, pooled, numbers)))
    show(f"{name} range of fold ROC AUCs", f"{score(fold_roc.min())} to {score(fold_roc.max())}")
    if name == "row-order":
        for label, text in boundary_lines(folds, months):
            show(label, text)
    if name == "forward":
        low, high = within_fold_interval(y, pooled, numbers)
        show("forward within-fold interval", f"{score(low)} to {score(high)}")
        covered = numbers >= 0
        show("forward pooled ROC AUC, not the forward score", score(roc_auc_score(y[covered], pooled[covered])))
