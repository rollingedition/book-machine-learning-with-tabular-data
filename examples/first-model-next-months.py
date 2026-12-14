"""Train one model on the 2008 calls and score it on the calls of March to June 2009, beside a constant score.

The point rests on the model's ROC AUC and average precision next to the constant score's: a score that ranks nothing
has a ROC AUC of 0.500 and an average precision equal to the base rate. The model is trained on 19 honest features only;
the duration column is left out because the team does not have it before the call.
"""
from lib import settings  # first: fixes threads and seeds, and makes warnings errors, before numerical libraries load
from lib import data, models, report
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

df = data.load_calls()
train, test = data.next_months_masks(df)

features = data.NUMERIC + data.CATEGORICAL  # the 19 honest features; duration and the planted columns are not here
X_train, y_train = df.loc[train, features], df.loc[train, data.TARGET]
X_test, y_test = df.loc[test, features], df.loc[test, data.TARGET].to_numpy()

model = models.make_hgb()  # the library's default early stopping is off here, for a reason set out in chapter 6
model.fit(X_train, y_train)
score = model.predict_proba(X_test)[:, 1]

# A constant score ranks nothing; its ROC AUC and average precision are the two floors to read the model against.
constant = np.zeros(len(y_test))
constant_auc = roc_auc_score(y_test, constant)
constant_ap = average_precision_score(y_test, constant)
assert constant_auc == 0.5
assert abs(constant_ap - y_test.mean()) < 1e-9  # with a constant score, average precision is the base rate

report.show("train calls (2008)", report.count(int(train.sum())))
report.show("test calls (March to June 2009)", report.count(int(test.sum())))
report.show("subscribed, test", report.count(int(y_test.sum())))
report.show("base rate, test", report.rate(y_test.mean()))
# The model reads a month value it never saw in training as missing, so count those test calls.
seen_months = set(df.loc[train, "month"].astype(str))
unseen = ~df.loc[test, "month"].astype(str).isin(seen_months)
report.show("test calls in months absent from training", report.count(int(unseen.sum())))
report.show("constant score, ROC AUC", report.score(constant_auc))
report.show("constant score, average precision", report.score(constant_ap))
report.show("model ROC AUC, test", report.score(roc_auc_score(y_test, score)))
report.show("model average precision, test", report.score(average_precision_score(y_test, score)))
