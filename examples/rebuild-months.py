"""Rebuild each call's year from the row order, then check the rebuilt months against the economic columns.

The file has no year. The rule starts at 2008 and adds a year at each row whose month number falls. The printed
"months with one combination" and "months sharing a combination" are the check that tests the rule: each
month has one set of the quarterly and monthly economic values, and no two months share one. The daily rate
euribor3m is left out of the check, because it changes from day to day.
"""
from lib import settings  # first: fixes threads and seeds, and makes warnings errors, before numerical libraries load
from lib import data, report

df = data.load_calls()

# The month names in the file, as numbers. The file's own calendar runs January to December.
MONTH_NUMBERS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
                 "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
numbers = [MONTH_NUMBERS[m] for m in df["month"].astype(str)]

years = data.reconstruct_years(numbers)
rebuilt = [f"{y:04d}-{m:02d}" for y, m in zip(years, numbers)]

# The rebuilt labels must match the call_month column exactly, row by row.
assert rebuilt == df[data.MONTH].astype(str).tolist()

four = [c for c in data.ECONOMIC if c != "euribor3m"]  # daily rate, left out of the check
combos = df[four].astype(str).agg("|".join, axis=1)    # one text key per call
by_month = df.assign(combo=combos).groupby(data.MONTH, observed=True)["combo"]

months = by_month.first()                       # one entry per month, in calendar order
per_month_combos = by_month.nunique()           # how many distinct combinations each month holds

report.show("months found", report.count(len(months)))
report.show("first month", str(months.index[0]))
report.show("last month", str(months.index[-1]))
report.show("distinct economic combinations", report.count(combos.nunique()))
report.show("months with one combination", report.count(int((per_month_combos == 1).sum())))
report.show("months sharing a combination", report.count(int(months.duplicated(keep=False).sum())))
