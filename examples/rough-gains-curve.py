"""Draw the cumulative gains curve of the next-months model against random calling, and print the top-tenth point.

The curve plots the share of the test calls made (highest score first) against the share of subscriptions found by
then. The printed share at the top tenth is the point on the curve the prose quotes; the marked point is drawn there.
"""
from lib import settings  # first: fixes threads and seeds, and makes warnings errors, before numerical libraries load
from lib import data, metrics, models, report
from lib.figures import ACCENT, MUTED, new_figure, save
import numpy as np

df = data.load_calls()
train, test = data.next_months_masks(df)

features = data.NUMERIC + data.CATEGORICAL
model = models.make_hgb()
model.fit(df.loc[train, features], df.loc[train, data.TARGET])
y = df.loc[test, data.TARGET].to_numpy()
score = model.predict_proba(df.loc[test, features])[:, 1]

order = metrics.rank_order(score)       # highest score first, ties by row order
# found_after[i] is the number of subscriptions among the first i calls made; the leading 0 is zero calls made.
found_after = np.concatenate([[0], np.cumsum(y[order])])
n = len(y)
k = metrics.budget_size(n, settings.BUDGET)  # calls in the top tenth
total = y.sum()

# Plot about 200 points along the curve, always including the top tenth, so the file stays small.
grid = np.unique(np.concatenate([np.round(np.linspace(1, n, 200)).astype(int), [k]]))
x = grid / n
gains = found_after[grid] / total

report.show("calls in the top tenth", report.count(k))
report.show("share of subscriptions in the top tenth", report.score(found_after[k] / total))

fig, ax = new_figure()
ax.plot(x, gains, color=ACCENT, label="model")
ax.plot([0, 1], [0, 1], color=MUTED, linestyle="--", label="random calling")
ax.scatter([k / n], [found_after[k] / total], color=ACCENT, zorder=3, label="top tenth")
ax.set_xlabel("share of the test calls made, highest score first")
ax.set_ylabel("share of subscriptions found")
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.legend(frameon=False)
save(fig, "rough-gains")
