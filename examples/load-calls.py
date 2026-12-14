"""Load the campaign's calls and count them by split, to show what the file holds.

The point rests on the printed rows, the development and later counts (they add up to the rows), and the two base rates. The first call is printed whole, as one row.
Reading the later calls here is descriptive: it counts them and their subscriptions, and no model is scored on them.
"""
from lib import settings  # first: fixes threads and seeds, and makes warnings errors, before numerical libraries load
from lib import data, report

df = data.load_calls()

dev = data.development_mask(df)
later = data.later_mask(df)

# The two periods cover every row once; if they did not, a split would silently drop calls.
assert dev.sum() + later.sum() == len(df)

report.show("rows", report.count(len(df)))
report.show("columns", report.count(df.shape[1]))
report.show("subscribed", report.count(int(df[data.TARGET].sum())))
report.show("base rate, all calls", report.rate(df[data.TARGET].mean()))
report.show("calls, development", report.count(int(dev.sum())))
report.show("calls, later", report.count(int(later.sum())))
report.show("base rate, development", report.rate(df.loc[dev, data.TARGET].mean()))
report.show("base rate, later", report.rate(df.loc[later, data.TARGET].mean()))
# The honest features are the numeric and categorical columns; the target, the month key, duration and the
# planted columns are not among them.
report.show("honest features", report.count(len(data.NUMERIC) + len(data.CATEGORICAL)))
# The first call as one whole row, in file order. The planted columns are left out: chapter 4 takes them up.
print(df.drop(columns=data.PLANTED).iloc[[0]].T.to_string())
