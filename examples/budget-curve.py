"""Count the subscriptions found, the precision and the lift in the top calls of three scores, at three budgets.

A budget is the share of calls the team can make, taken from the top of each model's ranking. Lift is the precision
at the budget divided by the base rate of the test calls. Where a score has tied calls at the cut, the number of
tied calls is printed, because the calls the budget leaves out are then decided by row order. The count with the tied
calls credited at their group's rate is printed too: that is the average over a random tie-break, and it equals the
plain count where no call is tied at the cut.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np
from lib import report
from lib.baselines import one_column_rule, logistic_baseline, first_model_probabilities
from lib.data import TARGET, load_calls, next_months_masks
from lib.metrics import found_at_budget, rank_order, budget_size

df = load_calls()
train_mask, test_mask = next_months_masks(df)
train, test = df[train_mask], df[test_mask]
y = test[TARGET].to_numpy()
base_rate = float(y.mean())
report.show("test base rate", report.rate(base_rate))

models = {
    "poutcome rule": one_column_rule(train, test, "poutcome"),
    "logistic baseline": logistic_baseline(train, test),
    "chapter 1 model": first_model_probabilities(train, test),
}
ties_shared = {}
for share in (0.05, 0.10, 0.20):
    report.show(f"top {share:.2f} calls", report.count(budget_size(len(y), share)))
    for name, score in models.items():
        calls, found, precision = found_at_budget(y, score, share)
        # The score of the last call inside the budget, and how many calls share that score.
        cut_score = score[rank_order(score)[calls - 1]]
        tied = int(np.sum(score == cut_score))
        report.show(f"top {share:.2f} {name} subscriptions found", report.count(found))
        report.show(f"top {share:.2f} {name} precision", report.rate(precision))
        report.show(f"top {share:.2f} {name} lift", report.score(precision / base_rate))
        report.show(f"top {share:.2f} {name} calls tied at the cut", report.count(tied))
        # Calls tied at the cut are credited at their group's rate, which a random tie-break gives on average.
        above = score > cut_score
        shared = y[above].sum() + (calls - above.sum()) * y[score == cut_score].mean()
        ties_shared[(share, name)] = shared
        report.show(f"top {share:.2f} {name} subscriptions found, ties shared", f"{shared:,.1f}")
        report.show(f"top {share:.2f} {name} lift, ties shared", report.score(shared / calls / base_rate))
# At the 0.20 budget the rule and chapter 1's model find the same subscriptions once their ties are shared.
assert abs(ties_shared[(0.20, "poutcome rule")] - ties_shared[(0.20, "chapter 1 model")]) < 0.05
