"""Grow trees of depth 1 to 8 and score each on its training folds and on the forward folds, to see where a tree overfits.

Each depth is fitted on the training calls of each forward fold, and the training score is the ROC AUC of that fit on
its own training calls, averaged over the four folds. The forward score is the within-month ROC AUC of the pooled
forward predictions. The figure plots both against depth.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np

from lib import report
from lib.data import TARGET, development_mask, load_calls
from lib.figures import ACCENT, MUTED, new_figure, save
from lib.metrics import roc_auc_by_hand
from lib.splits import forward_predictions
from lib.trees import make_tree, tree_columns, within_score_line

DEPTHS = list(range(1, 9))

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
X = tree_columns(dev)
y = dev[TARGET].to_numpy()
months = dev["call_month"].to_numpy()


def fitted_on_fold(depth, training_scores):
    """Return the fit_predict of one depth: it records the training ROC AUC of each fold in `training_scores`."""
    def fit_predict(X_train, y_train, X_valid):
        model = make_tree(depth).fit(X_train, y_train)
        training_scores.append(roc_auc_by_hand(y_train, model.predict_proba(X_train)[:, 1]))
        return model.predict_proba(X_valid)[:, 1]
    return fit_predict


train_curve = []
forward_curve = []
for depth in DEPTHS:
    training_scores = []
    pooled = forward_predictions(fitted_on_fold(depth, training_scores), X, y, months)
    train_value = float(np.mean(training_scores))
    report.show(f"depth {depth}, mean ROC AUC on the training calls of the four forward folds", report.score(train_value))
    forward_value = within_score_line(f"depth {depth}, within-month ROC AUC on the forward folds", y, months, pooled,
                                     roc_auc_by_hand)
    train_curve.append(train_value)
    forward_curve.append(forward_value)

fig, ax = new_figure()
ax.plot(DEPTHS, train_curve, color=MUTED, label="training calls")
ax.plot(DEPTHS, forward_curve, color=ACCENT, label="forward folds, within month")
ax.set_xlabel("depth of the tree (splits from the root)")
ax.set_ylabel("ROC AUC")
ax.set_xticks(DEPTHS)
ax.legend(frameon=False)
save(fig, "depth-scores")
