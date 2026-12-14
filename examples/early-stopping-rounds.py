"""Stop LightGBM on a forward month and compare the round it stops at with round 500, scored on the later forward months.

The model is trained on the 2008 calls. Its stopping set is the March 2009 calls: training stops once the log loss on
that set has not improved for 20 rounds, at most 500 rounds, and the model keeps the best round. The scores are the
within-month ROC AUC on April to June 2009, which the model has not seen. A second model runs the full 500 rounds
without stopping, so its round 500 can be scored; the early-stopped model keeps only the rounds it trained.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and LightGBM)
import lightgbm as lgb

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.intervals import within_month_interval, within_month_paired
from lib.metrics import roc_auc_by_hand, within_month
from lib.trees import RESAMPLES, make_lightgbm

HONEST = list(NUMERIC) + list(CATEGORICAL)
ROUNDS = 500

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
train = dev[dev["call_month"] < "2009-01"]
stop = dev[dev["call_month"] == "2009-03"]
test = dev[dev["call_month"].isin(["2009-04", "2009-05", "2009-06"])]
y_test = test[TARGET].to_numpy()
month_test = test["call_month"].to_numpy()

stopped = make_lightgbm(n_estimators=ROUNDS)
stopped.fit(train[HONEST], train[TARGET], eval_X=stop[HONEST], eval_y=stop[TARGET],
            callbacks=[lgb.early_stopping(20, verbose=False)])
best = int(stopped.best_iteration_)

full = make_lightgbm(n_estimators=ROUNDS)
full.fit(train[HONEST], train[TARGET])

report.show("calls trained on", report.count(len(train)))
report.show("calls in the stopping set (March 2009)", report.count(len(stop)))
report.show("best round, stopped at 20 rounds without improvement", report.count(best))

score_best = stopped.predict_proba(test[HONEST], num_iteration=best)[:, 1]
score_full = full.predict_proba(test[HONEST], num_iteration=ROUNDS)[:, 1]


def print_within(label, score):
    """Print the within-month ROC AUC of `score` on the test calls, with its interval."""
    value = within_month(y_test, score, month_test, roc_auc_by_hand)
    low, high = within_month_interval(y_test, score, month_test, roc_auc_by_hand, n=RESAMPLES)
    report.show(label, f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)}; "
                       f"{report.count(len(y_test))} calls)")


print_within(f"within-month ROC AUC on April to June 2009, round {best}", score_best)
print_within(f"within-month ROC AUC on April to June 2009, round {ROUNDS}", score_full)
difference, low, high = within_month_paired(y_test, score_best, score_full, month_test, roc_auc_by_hand, n=RESAMPLES)
report.show(f"difference, round {best} minus round {ROUNDS}",
            f"{report.score(difference)} (95% interval {report.score(low)} to {report.score(high)}; "
            f"{report.count(len(y_test))} calls)")
