"""Compare each validation scheme's within-fold ROC AUC with the later calls' score, which is scored once.

The four schemes and their summary are those of `four-ways-to-split`: the ROC AUC inside each validation fold, averaged
with weights equal to the fold's calls. The later calls get the same summary, within each later month, so the two
sides compare like with like. Their pooled score, over all the later calls, is printed beside it. The later scores are
those of `make_hgb()` trained on all development calls, the one model every scheme would hand over: no scheme changes
the model, so one refit gives the score for all four. `later_rows` accepts this claim's name only.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
from sklearn.metrics import roc_auc_score

from lib.data import CATEGORICAL, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.figures import ACCENT, INK, new_figure, save
from lib.metrics import within_month
from lib.report import count, score, show
from lib.schemes import pooled_lines, scheme_within_fold, scorable_calls, within_month_lines
from lib.splits import fit_hgb, later_rows

FEATURES = NUMERIC + CATEGORICAL  # the 19 honest features

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
X = dev[FEATURES]
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()

scheme_values = scheme_within_fold(X, y, months)  # 18 fits in all (5, 5, 4 and 4)

# The later calls, scored once by the one model. `later_rows` accepts only this claim's name.
later = later_rows(df, "schemes-against-later-months")
later_y = later[TARGET].to_numpy().astype(int)
later_month = later[MONTH].to_numpy()
later_predicted = fit_hgb(X, y, later[FEATURES])
kept_y, kept_predicted, kept_month, scored, left_out = scorable_calls(later_y, later_predicted, later_month)
later_within = within_month(kept_y, kept_predicted, kept_month, roc_auc_score)

show("later calls", count(len(later_y)))
show("later subscribed", count(int(later_y.sum())))
show("later base rate", score(later_y.mean()))
show("later months scored within", count(scored))
show("later months left out", count(left_out))
show("later calls left out of within-month", count(len(later_y) - len(kept_y)))
lines = pooled_lines("later", later_y, later_predicted) + within_month_lines("later", kept_y, kept_predicted, kept_month)
for label, text in lines:
    show(label, text)
for name, value in scheme_values.items():
    show(f"{name} within-fold ROC AUC", score(value))
    show(f"{name} later minus within-fold", score(later_within - value))

# One point per scheme's within-fold ROC AUC, and the later within-month score as a dashed line.
fig, ax = new_figure()
ax.plot(list(scheme_values), list(scheme_values.values()), "o", color=ACCENT, label="within-fold ROC AUC")
ax.axhline(later_within, color=INK, linestyle="--", label="later calls, within-month ROC AUC")
ax.set_ylabel("ROC AUC")
ax.legend(frameon=False, fontsize=8)
save(fig, "four-schemes")
