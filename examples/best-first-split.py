"""Scan every cut of three columns for the first split of a tree, by log loss, and check the answer against scikit-learn.

The calls are the 2008 calls. A cut sends the calls with a value at or below it to the left child; the loss is the mean
log loss of the two children, each predicted at its own subscribed rate. The split with the lowest loss is the one a
decision tree makes first. scikit-learn's depth-one tree on the same calls, with the log loss criterion, must choose
the same column and the same left child.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np
from sklearn.tree import DecisionTreeClassifier

from lib import report
from lib.data import TARGET, load_calls
from lib.trees import best_split

COLUMNS = ["age", "campaign", "euribor3m"]

df = load_calls()
train = df[df["call_month"] < "2009-01"]  # the 2008 calls
y = train[TARGET].to_numpy(dtype=float)
rate = y.mean()
base = float(-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate)))  # mean log loss with no split

report.show("calls", report.count(len(train)))
report.show("base log loss, no split", report.score(base))

cuts = {}
for col in COLUMNS:
    cut, loss = best_split(train[col].to_numpy(dtype=float), y)
    cuts[col] = (cut, loss)
    report.show(f"best cut of {col}", report.score(cut))
    report.show(f"log loss after the best cut of {col}", report.score(loss))

chosen = min(COLUMNS, key=lambda col: cuts[col][1])  # on a tie, the column listed first
cut, loss = cuts[chosen]
left_by_hand = int(np.sum(train[chosen].to_numpy(dtype=float) <= cut))
report.show("chosen column", chosen)
report.show("chosen cut", report.score(cut))
report.show("log loss after the chosen cut", report.score(loss))
report.show("calls on the left, by hand", report.count(left_by_hand))

tree = DecisionTreeClassifier(criterion="log_loss", max_depth=1, random_state=0)
tree.fit(train[COLUMNS].to_numpy(dtype=float), train[TARGET])
feature = COLUMNS[tree.tree_.feature[0]]
left_by_tree = int(tree.tree_.n_node_samples[tree.tree_.children_left[0]])
threshold = float(tree.tree_.threshold[0])
report.show("scikit-learn first split column", feature)
report.show("scikit-learn threshold (midpoint of the two values around it)", report.score(threshold))
report.show("calls on the left, scikit-learn", report.count(left_by_tree))
report.show("same column and same left calls", "yes" if feature == chosen and left_by_tree == left_by_hand else "no")
