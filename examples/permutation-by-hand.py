"""Shuffle each column of two fitted models and measure the drop in ROC AUC on June 2009, and check the drops against scikit-learn.

The models are trained on the development calls before June 2009. June 2009 is one month, so the ROC AUC here is within
month. The check is the largest difference between these drops and scikit-learn's permutation_importance.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.explain import competition_ranks, permutation_by_hand, ranked, sklearn_permutation, within_month_with_interval
from lib.linear import make_final_logistic
from lib.models import make_hgb

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
features = NUMERIC + CATEGORICAL
X = dev[features]
y = dev[TARGET].to_numpy()
months = dev["call_month"].astype(str).to_numpy()
before = months < "2009-06"
june = months == "2009-06"
X_june, y_june = X[june], y[june]

models = {"carried logistic regression": make_final_logistic(), "HistGradientBoostingClassifier": make_hgb()}
for label, model in models.items():
    model.fit(X[before], y[before])
    june_text, june_interval = within_month_with_interval(y_june, model.predict_proba(X_june)[:, 1], months[june])
    report.show(f"{label}, ROC AUC on June 2009 ({report.count(len(y_june))} calls, one month)", june_text)
    report.show(f"{label}, ROC AUC on June 2009, 95% interval", june_interval)
    drops = permutation_by_hand(lambda frame: model.predict_proba(frame)[:, 1], X_june, y_june, features)
    ranks = competition_ranks(drops)
    for name, drop in ranked(drops, 5):
        report.show(f"{label}, rank {ranks[name]}, drop for {name}", report.score(drop))
    reference = sklearn_permutation(model, X_june, y_june)
    gap = max(abs(drops[name] - reference[name]) for name in features)
    report.show(f"{label}, largest difference from scikit-learn's permutation_importance", report.score(gap))
