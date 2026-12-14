"""Print the four forward folds, then write the grouped folds by hand and check them against GroupKFold(5).

The forward folds come from `forward_folds` in `lib.splits`: each fold validates on one month from March to June 2009
and trains on every earlier development call. The grouped check writes out how GroupKFold assigns whole months to five
folds (the largest month goes to the lightest fold so far), and counts the calls whose fold differs from scikit-learn's.
The count should be 0.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np
from sklearn.model_selection import GroupKFold

from lib.data import MONTH, development_mask, load_calls
from lib.report import count, show
from lib.splits import FORWARD_MONTHS, forward_folds

df = load_calls()
dev = df[development_mask(df)]
months = dev[MONTH].to_numpy()

for number, (train_index, valid_index) in enumerate(forward_folds(months, FORWARD_MONTHS), start=1):
    show(f"fold {number} validation month", sorted(set(months[valid_index]))[0])
    show(f"fold {number} validation calls", count(len(valid_index)))
    show(f"fold {number} training calls", count(len(train_index)))
    show(f"fold {number} training months", count(len(set(months[train_index]))))


def grouped_by_hand(group_of_row):
    """Return the fold (0 to 4) of each row, as GroupKFold(5) assigns whole groups to folds.

    Groups are taken largest first; each goes to the fold with the fewest rows so far. Equal sizes keep the
    reverse of the order of the groups' first values, because GroupKFold sorts them with a stable argsort and
    reverses the result, and the check below compares the two.
    """
    groups, group_index = np.unique(group_of_row, return_inverse=True)
    sizes = np.bincount(group_index)
    order = np.argsort(sizes, kind="stable")[::-1]
    fold_rows = np.zeros(5)
    fold_of_group = np.zeros(len(groups), dtype=int)
    for group in order:
        lightest = int(np.argmin(fold_rows))
        fold_rows[lightest] += sizes[group]
        fold_of_group[group] = lightest
    return fold_of_group[group_index]


# `lib.splits.grouped_folds` is GroupKFold itself, so checking it would compare the library with itself. The
# hand version is written out here instead.
by_hand = grouped_by_hand(months)

# GroupKFold's own assignment: the row positions of each test fold, numbered 0 to 4 in the order it yields them.
from_sklearn = np.empty(len(months), dtype=int)
for fold, (_, valid_index) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(months)), groups=months)):
    from_sklearn[valid_index] = fold

show("grouped check calls", count(len(months)))
mismatched = int((by_hand != from_sklearn).sum())
show("calls in a different fold from GroupKFold", count(mismatched))
assert mismatched == 0
