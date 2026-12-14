"""Fit skrub's TableVectorizer on the 19 honest columns, print the encoding it chooses for each, and score boosting on it.

The vectorizer is fitted on the training calls of forward fold 4 (the 2008 calls and March to May 2009), so June 2009
is scored by a model that has not seen it. It chooses an encoder for each column from the column's type and number of
levels; the example prints each choice (the class name) sorted by column, the width of its output, and the pooled
score of boosting on that output with its interval.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before scikit-learn and skrub load)
import numpy as np
import skrub

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.intervals import bootstrap_interval
from lib.metrics import roc_auc_by_hand
from lib.models import make_hgb

HONEST = list(NUMERIC) + list(CATEGORICAL)
LAST_FOLD_MONTH = "2009-06"

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
train = months < LAST_FOLD_MONTH
valid = months == LAST_FOLD_MONTH

vectorizer = skrub.TableVectorizer().fit(dev.loc[train, HONEST])
X_train = vectorizer.transform(dev.loc[train, HONEST]).to_numpy(dtype=float)
X_valid = vectorizer.transform(dev.loc[valid, HONEST]).to_numpy(dtype=float)

for column in sorted(vectorizer.transformers_):
    report.show(f"encoding for {column}", type(vectorizer.transformers_[column]).__name__)
report.show("output columns", report.count(X_train.shape[1]))

model = make_hgb().fit(X_train, dev.loc[train, TARGET].to_numpy())
y_valid = dev.loc[valid, TARGET].to_numpy()
scores = model.predict_proba(X_valid)[:, 1]
low, high = bootstrap_interval(y_valid, scores, roc_auc_by_hand)
value = roc_auc_by_hand(y_valid, scores)
report.show("boosting on the vectorized June 2009 calls, ROC AUC",
            f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)}; "
            f"{report.count(len(y_valid))} calls)")
