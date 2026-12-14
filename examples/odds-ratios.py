"""Read the logistic regression: the five numeric columns with the largest coefficients, as odds ratios per raw unit.

The model is the one-hot logistic regression of `sentinel-as-missing`'s comparison with `pdays` as a number and `age` as
one scaled column, fitted once on all development calls at the chosen penalty. Its coefficients are on standardised
columns, so each is divided by the column's scale to give the change in odds for one raw unit (`odds_ratio_per_unit`).
An odds ratio describes this model's fit to these calls; it does not say what one more unit does to a client. One
category level is read the same way against a reference level. The same readings at `alpha = 1.0` show what the chosen
penalty does to them. The example scores nothing.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import onehot_scaled_pipeline
from lib.linear import FINAL_ALPHA, odds_readings

SHOWN = 5
LEVEL_COLUMN, LEVEL, REFERENCE = "poutcome", "success", "nonexistent"  # one level read against the reference level
LEVEL_LABEL = f"{LEVEL_COLUMN} = {LEVEL} against reference level {REFERENCE}"

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
X, y = dev[list(NUMERIC) + list(CATEGORICAL)], dev[TARGET].to_numpy()


def fit(alpha):
    return onehot_scaled_pipeline(NUMERIC, CATEGORICAL, alpha).fit(X, y)


model = fit(FINAL_ALPHA)
# The columns with the largest absolute slopes at the chosen penalty; ties go to the name that sorts first. The
# penalty-1.0 fit below reads the same columns and the same level.
slopes = model.named_steps["logistic"].coef_[0][: len(NUMERIC)]
order = sorted(range(len(NUMERIC)), key=lambda i: (-abs(slopes[i]), NUMERIC[i]))
shown = sorted(order[:SHOWN], key=lambda i: NUMERIC[i])
report.show("development calls", report.count(len(dev)))

ratios, level_ratio = odds_readings(model, NUMERIC, CATEGORICAL, LEVEL_COLUMN, LEVEL, REFERENCE)
for i in shown:
    report.show(f"{NUMERIC[i]}, odds ratio per raw unit", report.score(ratios[i]))
report.show(f"{LEVEL_LABEL}, odds ratio", report.score(level_ratio))

ratios_weak, level_ratio_weak = odds_readings(fit(1.0), NUMERIC, CATEGORICAL, LEVEL_COLUMN, LEVEL, REFERENCE)
for i in shown:
    report.show(f"{NUMERIC[i]}, odds ratio per raw unit, alpha 1.0", report.score(ratios_weak[i]))
report.show(f"{LEVEL_LABEL}, odds ratio, alpha 1.0", report.score(level_ratio_weak))
