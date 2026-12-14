"""Count the two codes in the development calls that stand for something other than a value: `unknown` and 999.

`unknown` is a level of a categorical column: the client's answer was not recorded, which is a real answer for some
clients. `pdays` is the number of days since the client was last called, and 999 means never called before, so it is a
sentinel: a number that stands for a state. The example prints how many calls carry each code, and the subscribed rate
of the calls with each value of `pdays` (a descriptive count, no model).
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before pandas loads)

from lib import report
from lib.data import CATEGORICAL, TARGET, development_mask, load_calls

SENTINEL = 999

df = load_calls()
dev = df[development_mask(df)]
report.show("development calls", report.count(len(dev)))

for column in sorted(CATEGORICAL):
    report.show(f"unknown in {column}", report.count(int((dev[column] == "unknown").sum())))

never_called = dev["pdays"] == SENTINEL
report.show("calls with pdays 999", report.count(int(never_called.sum())))
report.show("share of calls with pdays 999", report.rate(never_called.mean()))
report.show(
    "subscribed rate, pdays 999",
    report.rate(dev.loc[never_called, TARGET].mean()) + f" ({report.count(int(never_called.sum()))} calls)",
)
report.show(
    "subscribed rate, other pdays",
    report.rate(dev.loc[~never_called, TARGET].mean()) + f" ({report.count(int((~never_called).sum()))} calls)",
)
