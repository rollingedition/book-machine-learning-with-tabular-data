"""Compare the mean predicted probability of the next-months model with the rate observed on the same calls.

The point rests on the two printed rates: the model's mean probability and the observed base rate on the calls of March
to June 2009. Why the two differ is not something this example shows.
"""
from lib import settings  # first: fixes threads and seeds, and makes warnings errors, before numerical libraries load
from lib import data, models, report

df = data.load_calls()
train, test = data.next_months_masks(df)

features = data.NUMERIC + data.CATEGORICAL
model = models.make_hgb()
model.fit(df.loc[train, features], df.loc[train, data.TARGET])
p = model.predict_proba(df.loc[test, features])[:, 1]

report.show("mean predicted probability, test", report.rate(p.mean()))
report.show("observed rate, test", report.rate(df.loc[test, data.TARGET].mean()))
