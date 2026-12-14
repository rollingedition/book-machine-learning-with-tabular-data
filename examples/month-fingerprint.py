"""Show that the economic columns identify the month: each combination of four economic columns that hold one value
per month belongs to one month only, so the month of a call can be read from its economic columns.

The file gives no year, and the months are rebuilt from the calls' order. The fingerprint lines count how many months
share a combination (0 expected). The fifth economic column, `euribor3m`, changes inside a month, so the all-five count
is printed too, for contrast.
"""
from lib import settings  # first, so thread limits and warnings apply before pandas below
from lib.data import ECONOMIC, MONTH, development_mask, load_calls
from lib.report import count, show

# Four economic columns with one value per month. `euribor3m` is left out of the fingerprint: it moves inside a month,
# so every change in it would split one month into several combinations.
FIXED_WITHIN_MONTH = [column for column in ECONOMIC if column != "euribor3m"]

df = load_calls()
dev = df[development_mask(df)]

show("development calls", count(len(dev)))
show("development months", count(dev[MONTH].nunique()))
# Calls in each development month, in month order: the months with calls, and how many are nearly empty.
for month, calls in dev.groupby(MONTH).size().items():
    show(f"calls in {month}", count(int(calls)))

# One row per distinct combination: the earliest month it covers, how many months it covers, and its calls.
fingerprint = dev.groupby(FIXED_WITHIN_MONTH).agg(
    month=(MONTH, "min"),
    months=(MONTH, "nunique"),
    calls=(MONTH, "size"),
)
show("combinations of the four columns", count(len(fingerprint)))
show("months sharing a combination", count(int((fingerprint["months"] > 1).sum())))

# Listed in month order. Each line is one combination: its four values, then its month and its call count.
for number, (values, row) in enumerate(fingerprint.sort_values("month").iterrows(), start=1):
    labels = " ".join(f"{column} {value:.3f}" for column, value in zip(FIXED_WITHIN_MONTH, values))
    print(f"combination {number:02d}: {labels}; month {row['month']}; calls {count(row['calls'])}")

# The fifth column, for contrast: its values differ inside a month, so the combinations are more numerous.
with_euribor = dev.groupby(ECONOMIC).agg(months=(MONTH, "nunique"))
show("combinations of all five economic columns", count(len(with_euribor)))
show("months sharing one of those combinations", count(int((with_euribor["months"] > 1).sum())))
show(
    "most distinct euribor3m values in one month",
    count(int(dev.groupby(MONTH)["euribor3m"].nunique().max())),
)

# The fingerprint holds only if no combination of the four covers two months.
assert (fingerprint["months"] == 1).all()
