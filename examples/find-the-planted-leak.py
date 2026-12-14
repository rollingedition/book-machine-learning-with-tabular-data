"""Run two checks on all 22 candidate columns, and show which planted columns they flag and what they add.

The candidates are the 19 honest features and the three planted columns, which the checks are not told about. The
one-column check scores each candidate alone on the forward folds, as the within-month ROC AUC (each validation month
scored alone, averaged with weights equal to its calls), and flags the turned-round score at or above
`ONE_COLUMN_FLAG`. The adversarial check scores each candidate alone on whether it tells the later calls from the
development calls, and flags at `ADVERSARIAL_FLAG`; it also flags honest economic columns, which are known at the call,
so their names are a question for the reader, not a leak. Last, each planted column is added to the 19 honest features,
and the within-month forward score is printed with and without it, on the same forward calls, with the paired interval
of the difference. The honest columns' one-column intervals are in one-column-models; they are not repeated here, so the
example stays within its time.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np

from lib.data import CATEGORICAL, MONTH, NUMERIC, PLANTED, TARGET, development_mask, later_mask, load_calls
from lib.leaks import (ADVERSARIAL_FLAG, ONE_COLUMN_FLAG, adversarial_one_column, flags, honest_and_planted_forward,
                       one_column_report, within_month_draws)
from lib.report import count, score, show
from lib.splits import FORWARD_MONTHS, forward_months

HONEST = NUMERIC + CATEGORICAL  # the 19 features known before the call
CANDIDATES = HONEST + PLANTED  # the 22 columns both checks read

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
y = dev[TARGET].to_numpy().astype(int)
months = dev[MONTH].to_numpy()
forward_y = y[np.isin(months, FORWARD_MONTHS)]
forward_month = forward_months(months)
# One set of within-month resamples serves every score below, as they all score the same forward calls.
draws = within_month_draws(forward_y, forward_month)
show("candidate columns", str(len(CANDIDATES)))
show("forward calls", count(len(forward_y)))

# The one-column check: each candidate alone, its within-month forward score turned round.
lines, turned = one_column_report(dev, y, months, CANDIDATES, PLANTED, forward_y, forward_month, draws)
for label, text in lines:
    show(label, text)
forward_flagged = flags(turned, ONE_COLUMN_FLAG)
show("one-column flag at", score(ONE_COLUMN_FLAG))
show("one-column flagged columns", ", ".join(forward_flagged) or "none")

# The adversarial check: each candidate alone, scored on whether it tells the later calls apart.
adversarial = dict(adversarial_one_column(df, CANDIDATES, later_mask(df)))
adversarial_flagged = sorted(column for column in CANDIDATES if adversarial[column] >= ADVERSARIAL_FLAG)
show("adversarial flag at", score(ADVERSARIAL_FLAG))
show("adversarial flagged columns", ", ".join(adversarial_flagged) or "none")
for column in PLANTED:
    show(f"{column} (planted), one-column adversarial ROC AUC", score(adversarial[column]))
caught = [column for column in PLANTED if column in forward_flagged or column in adversarial_flagged]
show("planted columns caught by either check", ", ".join(sorted(caught)) or "none")

# The forward score of the 19 honest features, then with each planted column added, on the same forward calls.
for label, text in honest_and_planted_forward(dev, y, months, HONEST, PLANTED, forward_y, forward_month, draws):
    show(label, text)
