"""Compare the permutation ranking on June 2009 with the ranking on the later calls, for both models.

The June ranking comes from the models trained before June 2009. The later calls (July 2009 to November 2010) are scored
by the models trained on all development calls. On the later calls each shuffle stays inside its month, and the score is
the within-month ROC AUC.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.data import CATEGORICAL, ECONOMIC, MONTH, NUMERIC, TARGET, development_mask, later_mask, load_calls
from lib.explain import (competition_ranks, constant_within_month, permutation_by_hand, ranked,
                         within_month_with_interval)
from lib.linear import make_final_logistic
from lib.models import make_hgb

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
later = df[later_mask(df)].reset_index(drop=True)
features = NUMERIC + CATEGORICAL
X = dev[features]
y = dev[TARGET].to_numpy()
months = dev["call_month"].astype(str).to_numpy()
before = months < "2009-06"
june = months == "2009-06"
X_later, y_later = later[features], later[TARGET].to_numpy()
later_months = later[MONTH].astype(str).to_numpy()

report.show("economic columns that take one value in every month", ", ".join(constant_within_month(df, ECONOMIC, MONTH)))

for label, make_model in [("carried logistic regression", make_final_logistic),
                          ("HistGradientBoostingClassifier", make_hgb)]:
    june_model = make_model().fit(X[before], y[before])
    all_model = make_model().fit(X, y)
    june_drops = permutation_by_hand(lambda frame: june_model.predict_proba(frame)[:, 1], X[june], y[june], features)
    later_drops = permutation_by_hand(lambda frame: all_model.predict_proba(frame)[:, 1], X_later, y_later, features,
                                      month=later_months)
    later_ranks = competition_ranks(later_drops)
    june_ranks = competition_ranks(june_drops)
    later_scores = all_model.predict_proba(X_later)[:, 1]
    later_text, later_interval = within_month_with_interval(y_later, later_scores, later_months)
    report.show(f"{label}, later calls, within-month ROC AUC", later_text)
    report.show(f"{label}, later calls, within-month ROC AUC, 95% interval", later_interval)
    for name, drop in ranked(june_drops, 5):
        report.show(f"{label}, June 2009, rank {june_ranks[name]}", f"{name}, drop {report.score(drop)}")
    for name, drop in ranked(later_drops, 5):
        report.show(f"{label}, later calls, rank {later_ranks[name]}", f"{name}, drop {report.score(drop)}")
    for name in ECONOMIC:
        report.show(f"{label}, June 2009, drop for {name}", f"{report.score(june_drops[name])} (rank {june_ranks[name]})")
    for name in ECONOMIC:
        report.show(f"{label}, later calls, drop for {name}", f"{report.score(later_drops[name])} (rank {later_ranks[name]})")
