"""Score TabICLv2's recorded predictions on the first 1,000 later calls, beside boosting and the logistic regression fitted
on the same 3,000 development calls and on all development calls.

TabICLv2's predictions were recorded by `recordings/tabicl-predictions.py`: the run takes about 53 seconds on 2 threads,
over this book's 45-second budget for an example, so the run was made once, on the machine named in the recording's
manifest, and this example reads the file. The example checks that the recorded rows are the calls it would score. Every
score is within each month of the later calls and averaged, with an interval; each paired difference shows whether the
two models rank the calls differently.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn load)

import numpy as np

from lib import report
from lib.context import CONTEXT_ROWS, QUERY_ROWS, context_positions, print_paired, print_within_month, recorded_predictions
from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.linear import make_final_logistic
from lib.models import make_hgb
from lib.splits import later_rows

HONEST = list(NUMERIC) + list(CATEGORICAL)
CLAIM = "tabicl-same-rows"

df = load_calls()
dev = df[development_mask(df)]
context = df.iloc[context_positions(np.flatnonzero(development_mask(df)), CONTEXT_ROWS)]
query = later_rows(df, CLAIM).iloc[:QUERY_ROWS]
rows, tabicl = recorded_predictions()
assert np.array_equal(rows, query.index.to_numpy()), "the recorded rows are not the calls this example scores"
y, month = query[TARGET].to_numpy(), query[MONTH].to_numpy()

hgb_context = make_hgb().fit(context[HONEST], context[TARGET]).predict_proba(query[HONEST])[:, 1]
logistic_context = make_final_logistic().fit(context[HONEST], context[TARGET]).predict_proba(query[HONEST])[:, 1]
hgb_all = make_hgb().fit(dev[HONEST], dev[TARGET]).predict_proba(query[HONEST])[:, 1]
# The carried model: the best earlier model on development calls, named before any later call is scored, not chosen on them.
carried_all = make_final_logistic().fit(dev[HONEST], dev[TARGET]).predict_proba(query[HONEST])[:, 1]

report.show("context calls, development", report.count(len(context)))
report.show("development calls, all", report.count(len(dev)))
report.show("query calls, later", report.count(len(query)))
for name in sorted(set(month)):
    report.show(f"query calls, {name}", report.count(int((month == name).sum())))
print_within_month("TabICLv2 (recorded), context of 3,000, within-month ROC AUC", y, tabicl, month)
print_within_month("boosting make_hgb(), same context, within-month ROC AUC", y, hgb_context, month)
print_within_month("logistic regression, same context, within-month ROC AUC", y, logistic_context, month)
print_within_month("boosting make_hgb(), all development calls, within-month ROC AUC", y, hgb_all, month)
print_within_month("carried model (logistic regression), all development calls, within-month ROC AUC", y,
                   carried_all, month)
print_paired("difference, TabICLv2 minus boosting on the same context", y, tabicl, hgb_context, month)
print_paired("difference, TabICLv2 minus the logistic regression on the same context", y, tabicl, logistic_context,
             month)
print_paired("difference, carried model on all development calls minus TabICLv2", y, carried_all, tabicl, month)
