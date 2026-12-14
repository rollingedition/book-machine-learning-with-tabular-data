"""Compare a glass-box model (an explainable boosting machine) with the logistic regression and HistGradientBoosting on the
forward folds, within month, and list the largest terms of the glass-box model.

Each model is fitted on the training months of each forward fold and scored on its validation month. The scores are
within-month ROC AUCs on the 9,249 forward calls, with paired intervals for the differences. The glass-box model's terms
are read from the model of the last fold, fitted on the development calls before June 2009.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.explain import ebm_terms, make_ebm
from lib.linear import forward_scores, make_final_logistic, print_difference, print_score
from lib.splits import fit_hgb, forward_predictions

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
features = NUMERIC + CATEGORICAL
X = dev[features]
y = dev[TARGET].to_numpy()
months = dev["call_month"].astype(str).to_numpy()

kept = []


def fit_and_keep(X_train, y_train, X_valid):
    """Fit an EBM on a fold, keep it, and return its scores for the validation rows."""
    model = make_ebm().fit(X_train, y_train)
    kept.append(model)
    return model.predict_proba(X_valid)[:, 1]


ebm_scores = forward_predictions(fit_and_keep, X, y, months)
hgb_scores = forward_predictions(fit_hgb, X, y, months)
logistic_scores = forward_scores(make_final_logistic, X, y, months)
print_score("glass-box model (EBM), within-month ROC AUC on the forward folds", y, months, ebm_scores)
print_score("HistGradientBoostingClassifier, within-month ROC AUC on the forward folds", y, months, hgb_scores)
print_score("carried logistic regression, within-month ROC AUC on the forward folds", y, months, logistic_scores)
print_difference("EBM minus carried logistic regression", y, months, ebm_scores, logistic_scores)

for rank, (name, importance) in enumerate(ebm_terms(kept[-1], 5), start=1):
    report.show(f"EBM term, fitted before June 2009, rank {rank}, {name}", f"{float(importance):.3f}")
