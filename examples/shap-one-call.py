"""Explain one call's log-odds with SHAP values from TreeExplainer, on a boosting model that uses only numeric codes.

The model is trained on the 2008 calls, with the 19 columns as ordinal codes and no categorical splits, because
TreeExplainer does not reproduce the categorical splits of HistGradientBoostingClassifier. The additivity check runs on
every call of the next-months test: the base value plus the contributions must equal the model's log-odds.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np
import shap

from lib import report
from lib.data import TARGET, load_calls, next_months_masks
from lib.models import make_hgb
from lib.trees import tree_columns

df = load_calls()
train, test = next_months_masks(df)
X = tree_columns(df)
y = df[TARGET].to_numpy()
X_test = X[test]

model = make_hgb(categorical_features=None).fit(X[train], y[train])
scores = model.predict_proba(X_test)[:, 1]
best = int(np.argmax(scores))
explainer = shap.TreeExplainer(model)
values = explainer.shap_values(X_test)
base = float(np.ravel(explainer.expected_value)[0])
log_odds = model.decision_function(X_test)
report.show("largest additivity error over the next-months test calls",
            report.score(float(np.max(np.abs(base + values.sum(axis=1) - log_odds)))))

call = values[best]
report.show("subscription probability of the highest-scoring call", report.rate(scores[best]))
report.show("base value (log odds)", f"{base:.3f}")
largest = sorted(range(len(call)), key=lambda i: (-abs(call[i]), i))[:5]
for i in largest:
    report.show(f"  contribution of {X_test.columns[i]}", f"{call[i]:.3f}")
total = base + float(call.sum())
report.show("base plus all contributions", f"{total:.3f}")
report.show("model log odds for the call", f"{float(log_odds[best]):.3f}")
