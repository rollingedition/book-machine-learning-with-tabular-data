"""Compare boosting with `unknown` kept as a level against boosting with `unknown` replaced by a missing value.

Both models use the same 19 features on the same forward folds, so the paired interval compares only the coding of
`unknown`. Scores are within each forward month and averaged. The example prints both scores with their intervals, the
paired difference, and how many calls get a different score under the two codings.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np

from lib import report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.features import unknown_as_missing
from lib.linear import forward_scores, print_difference, print_score
from lib.models import make_hgb

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
months = dev["call_month"].to_numpy()
y = dev[TARGET].to_numpy()
features = list(NUMERIC) + list(CATEGORICAL)

kept = forward_scores(make_hgb, dev[features], y, months)
missing = forward_scores(make_hgb, unknown_as_missing(dev, CATEGORICAL)[features], y, months)

print_score("boosting, unknown kept as a level, within-month forward ROC AUC", y, months, kept)
print_score("boosting, unknown as a missing value, within-month forward ROC AUC", y, months, missing)
print_difference("difference, kept minus missing", y, months, kept, missing)
report.show("calls whose two scores differ", report.count(int(np.sum(kept != missing))))
