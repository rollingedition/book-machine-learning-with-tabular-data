"""Count the exact duplicate calls, and the validation calls that have an exact copy in their training rows.

A duplicate is a call whose honest columns and label match an earlier call in every value. The count depends on the
columns compared: 1,784 extra copies on the honest columns and label, and 12 when `duration` is compared too. The copies are counted
on all 41,188 calls. Under random 5-fold the validation calls with a copy in their training part are counted over the
development calls; under forward folds, the same is counted for the forward calls. No model is fitted here.
"""
from lib import settings  # first, so thread limits and warnings apply before the libraries below
import numpy as np

from lib.data import CATEGORICAL, DURATION, MONTH, NUMERIC, TARGET, development_mask, load_calls
from lib.report import count, show
from lib.splits import FORWARD_MONTHS, forward_folds, random_folds

HONEST = NUMERIC + CATEGORICAL  # the 19 features known before the call
df = load_calls()


def extra_copies(frame, columns):
    """Return how many rows repeat an earlier row in every one of `columns`: the rows beyond each first copy."""
    return int(frame.duplicated(subset=columns, keep="first").sum())


def keys(frame, columns):
    """Return one text key per row, built from the values of `columns`, so two rows match exactly or not at all."""
    return frame[columns].astype(str).agg("\x1f".join, axis=1).to_numpy()


show("calls in the file", count(len(df)))
show("extra copies, honest 19 plus label", count(extra_copies(df, HONEST + [TARGET])))
show("extra copies, honest 19, label and duration", count(extra_copies(df, HONEST + [TARGET, DURATION])))

dev = df[development_mask(df)].reset_index(drop=True)
y = dev[TARGET].to_numpy().astype(int)
dev_keys = keys(dev, HONEST + [TARGET])
months = dev[MONTH].to_numpy()

# A validation call counts when its key appears among the training rows of its fold.
random_hits = 0
for train_index, valid_index in random_folds(y):
    train_keys = set(dev_keys[train_index])
    random_hits += sum(key in train_keys for key in dev_keys[valid_index])
show("development calls", count(len(dev)))
show("random 5-fold, validation calls with a copy in training", count(random_hits))

forward_hits = 0
forward_calls = 0
for train_index, valid_index in forward_folds(months, FORWARD_MONTHS):
    train_keys = set(dev_keys[train_index])
    forward_calls += len(valid_index)
    forward_hits += sum(key in train_keys for key in dev_keys[valid_index])
show("forward folds, calls scored", count(forward_calls))
show("forward folds, validation calls with a copy in training", count(forward_hits))
