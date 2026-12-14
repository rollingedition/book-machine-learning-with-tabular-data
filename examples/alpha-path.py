"""Choose the penalty `alpha` on the forward folds, for the model the book carries: one-hot categories, scaled numbers and the age spline.

The grid starts at `alpha = 1.0` and goes up by powers of ten. Each value is fitted on each fold's training calls and
scored on the forward calls (March to June 2009), within each month and averaged, never on a later call. The first
value whose successor scores lower, or whose paired difference from its successor is not established, is the chosen
one. `lib.linear.FINAL_ALPHA` must hold that value, so every later example uses the same penalty.
The last lines fit a numeric-only model with the old `C` argument, which warns, and show that `C = 1 / alpha` gives the
same coefficients.
"""
from lib import report, settings  # noqa: F401  (settings first: thread limits and warnings apply before scikit-learn loads)
from lib.intervals import established
from lib.linear import (FINAL_ALPHA, c_argument_check, development_calls, forward_metrics, paired_verdict)

GRID = tuple(10.0 ** k for k in range(7))  # 1.0 to 1,000,000.0, by powers of ten

dev, y, y_fwd, month_fwd, path = development_calls()
auc, paired, interval = forward_metrics(y_fwd, month_fwd)

scores = {GRID[0]: path(GRID[0])}
report.show(f"alpha {GRID[0]}, within-month forward ROC AUC", report.score(auc(scores[GRID[0]])))
chosen = None
for previous, alpha in zip(GRID, GRID[1:]):
    scores[alpha] = path(alpha)
    report.show(f"alpha {alpha}, within-month forward ROC AUC", report.score(auc(scores[alpha])))
    if auc(scores[alpha]) < auc(scores[previous]):
        chosen = previous  # the score turns down at the next value, so the value before it is the choice
        break
if chosen is None:
    # The score never turns down on the grid: stop at the first step whose paired difference is not established.
    for previous, alpha in zip(GRID, GRID[1:]):
        _, low, high = paired(scores[alpha], scores[previous])
        if not established(low, high):
            chosen = previous
            break

assert chosen is not None, "the grid ended before the score turned down; widen GRID"
report.show("choosing rule", "the largest alpha, from 1.0 by powers of ten, before the within-month forward score falls "
                             "at the next value; if it never falls, the first alpha whose paired difference from the next is not established")
report.show("chosen alpha", f"{chosen:.1f}")
assert chosen == FINAL_ALPHA, "lib.linear.FINAL_ALPHA must hold the value this example chooses"
low, high = interval(scores[chosen])
report.show(f"alpha {chosen}, within-month forward ROC AUC, 95% interval",
            f"{report.score(low)} to {report.score(high)}; {report.count(len(y_fwd))} calls")

# The chosen value against alpha = 1.0, the penalty of the first model in the book.
difference, low, high = paired(scores[chosen], scores[GRID[0]])
report.show(f"paired difference, alpha {chosen} minus alpha 1.0, within-month forward ROC AUC",
            f"{report.score(difference)} (95% interval {report.score(low)} to {report.score(high)}; "
            f"{report.count(len(y_fwd))} calls)")
report.show("verdict", paired_verdict(low, high))

# `C` is the old argument, with C = 1 / alpha. Scikit-learn warns about it, so the warning is recorded here.
warning, text, largest = c_argument_check(dev, y)
report.show("warning from C=1.0", warning)
report.show("warning text", text)
report.show("largest coefficient difference, C=1.0 against alpha=1.0", report.score(largest))
