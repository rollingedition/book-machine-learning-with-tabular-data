"""Rank the next-months test calls by the model's probability and count what the top tenth finds.

The point rests on the subscriptions found in the top tenth against the base rate of the same calls. The budget is
the top tenth of the test calls (BUDGET in lib.settings). Ties in the score are broken by row order, by
`rank_order`, so the count does not depend on how the sort happens to fall.
"""
from lib import settings  # first: fixes threads and seeds, and makes warnings errors, before numerical libraries load
from lib import data, metrics, models, report

df = data.load_calls()
train, test = data.next_months_masks(df)

features = data.NUMERIC + data.CATEGORICAL
model = models.make_hgb()
model.fit(df.loc[train, features], df.loc[train, data.TARGET])
y_test = df.loc[test, data.TARGET].to_numpy()
score = model.predict_proba(df.loc[test, features])[:, 1]

order = metrics.rank_order(score)  # highest score first, ties broken by row order
calls = metrics.budget_size(len(y_test), settings.BUDGET)  # a tenth of the calls, rounded half up
found = int(y_test[order[:calls]].sum())
precision = found / calls
base = y_test.mean()

report.show("test calls", report.count(len(y_test)))
report.show("subscribed, test", report.count(int(y_test.sum())))
report.show("calls made", report.count(calls))
report.show("subscriptions found", report.count(found))
report.show("precision", report.rate(precision))
report.show("base rate, test", report.rate(base))
# Lift is precision divided by the base rate of the same calls; it is computed from the unrounded values.
report.show("lift at the top tenth", report.score(precision / base))
