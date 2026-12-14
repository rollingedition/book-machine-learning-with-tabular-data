"""Run TabICLv2 live on 1,000 development calls and score the first 500 calls of June 2009, beside the two earlier models.

The checkpoint is read from the offline cache: the runtime sets the cache's folder and blocks the network, so nothing is
downloaded. June 2009 is a development month, so these numbers are this one month's and make no claim about later calls.
The paired differences show whether TabICLv2 ranks these calls differently from the two models on the same context.
"""
from lib import settings  # first: thread limits and warnings apply before numpy and scikit-learn load

import numpy as np
from tabicl import TabICLClassifier

from lib import report
from lib.context import LIVE_CONTEXT_ROWS, LIVE_QUERY_ROWS, context_positions, ordinal_frame, print_paired
from lib.context import print_within_month, tabicl_checkpoint
from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.linear import make_final_logistic
from lib.models import make_hgb

HONEST = list(NUMERIC) + list(CATEGORICAL)

df = load_calls()
month = df[MONTH].to_numpy()
before_june = np.flatnonzero(development_mask(df) & (month < "2009-06"))
context_rows = context_positions(before_june, LIVE_CONTEXT_ROWS)
query_rows = np.flatnonzero(month == "2009-06")[:LIVE_QUERY_ROWS]
context, query = df.iloc[context_rows], df.iloc[query_rows]
y, query_month = query[TARGET].to_numpy(), month[query_rows]

settings.limit_torch()
frame = ordinal_frame(df)
model = TabICLClassifier(model_path=tabicl_checkpoint(), **settings.TABICL)
model.fit(frame.iloc[context_rows].to_numpy(), context[TARGET].to_numpy())
tabicl = model.predict_proba(frame.iloc[query_rows].to_numpy())[:, 1]
hgb = make_hgb().fit(context[HONEST], context[TARGET]).predict_proba(query[HONEST])[:, 1]
logistic = make_final_logistic().fit(context[HONEST], context[TARGET]).predict_proba(query[HONEST])[:, 1]

report.show("context calls, development before 2009-06", report.count(len(context)))
report.show("query calls, 2009-06", report.count(len(query)))
report.show("query calls subscribed", report.count(int(y.sum())))
print_within_month("TabICLv2 (live), within-month ROC AUC", y, tabicl, query_month)
print_within_month("boosting make_hgb(), same context, within-month ROC AUC", y, hgb, query_month)
print_within_month("logistic regression, same context, within-month ROC AUC", y, logistic, query_month)
print_paired("difference, TabICLv2 minus boosting on the same context", y, tabicl, hgb, query_month)
print_paired("difference, TabICLv2 minus the logistic regression on the same context", y, tabicl, logistic,
             query_month)
