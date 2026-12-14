"""Score each honest column alone on the forward folds, and list the columns a flag rule would call leaks.

Each column is the only input of a `make_hgb()`, fitted in each forward fold by `fit_hgb`. The forward score is the
within-month ROC AUC: each validation month is scored alone and the months are averaged with weights equal to their
calls, so a column that only marks the month scores 0.5. A score below 0.5 ranks the calls the wrong way round, so each
score is also printed turned round, as `max(score, 1 - score)`, and the interval (of the score, before turning) is
printed beside it. The flag rule is `ONE_COLUMN_FLAG` in `lib.leaks`: a turned-round score at or above it. The last
lines count, for each categorical column, the next-months test calls whose level never appears in the 2008 calls: a
model of that column can only guess for those calls.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np

from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls, next_months_masks
from lib.leaks import ONE_COLUMN_FLAG, flags, turned_round, within_month_auc_interval
from lib.metrics import roc_auc_by_hand, within_month
from lib.report import count, score, show
from lib.splits import FORWARD_MONTHS, fit_hgb, forward_months, forward_predictions

HONEST = NUMERIC + CATEGORICAL  # the 19 features known before the call

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()
forward_y = y[np.isin(months, FORWARD_MONTHS)]
forward_month = forward_months(months)
show("forward calls", count(len(forward_y)))

turned = {}
for column in HONEST:
    # The pooled forward predictions of a one-column model, in the order of the forward calls; scored within month.
    pooled = forward_predictions(fit_hgb, dev[[column]], y, months)
    raw = within_month(forward_y, pooled, forward_month, roc_auc_by_hand)
    turned[column] = turned_round(raw)
    low, high = within_month_auc_interval(forward_y, pooled, forward_month)
    show(f"{column}, within-month ROC AUC", score(raw))
    show(f"{column}, within-month interval", f"{score(low)} to {score(high)}")
    show(f"{column}, turned round", score(turned[column]))

# A stable sort keeps the order of HONEST for equal scores.
ranked = sorted(HONEST, key=lambda column: -turned[column])
for place, column in enumerate(ranked[:5], start=1):
    show(f"top five, place {place}", f"{column} {score(turned[column])}")

show("highest honest turned round", f"{ranked[0]} {score(turned[ranked[0]])}")
show("flag at", score(ONE_COLUMN_FLAG))
flagged = flags(turned)
show("honest columns flagged", ", ".join(flagged) if flagged else "none")

# The next-months test: a level is unseen when the 2008 calls, the training part, never have it.
train_mask, test_mask = next_months_masks(df)
train = df[train_mask]
test = df[test_mask]
show("next-months test calls", count(len(test)))
for column in sorted(CATEGORICAL):
    seen = set(train[column].astype(str))
    unseen = ~test[column].astype(str).isin(seen)
    show(f"{column}, test calls with a level unseen in 2008", count(int(unseen.sum())))
