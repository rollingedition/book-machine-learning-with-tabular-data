"""Encode the combined column `job|education` as a target encoding by hand, and match scikit-learn's TargetEncoder.

A target encoding replaces each level by a smoothed subscribed rate of that level's training calls. The training calls
are encoded from the other folds only (cross-fitting), so a call's own label never reaches its code. The example takes
the development calls, fits the 2008 calls, and prints how many levels they hold and the largest difference from
scikit-learn's TargetEncoder on the training calls and on the development calls from March to June 2009, which both
encode from all the 2008 calls.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before scikit-learn loads)
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import TargetEncoder

from lib import report
from lib.data import TARGET, development_mask, load_calls, next_months_masks
from lib.encode import target_encode_by_hand
from lib.features import job_by_education
from lib.settings import SEED

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
train_mask, _ = next_months_masks(dev)
other_mask = ~train_mask
levels = job_by_education(dev).to_numpy(dtype=object)
y = dev[TARGET].to_numpy(dtype=float)

by_hand = target_encode_by_hand(levels, y, train_mask)

# scikit-learn's encoder takes a splitter as `cv`; its own shuffle and random_state arguments warn at this version.
splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
encoder = TargetEncoder(smooth="auto", cv=splitter)
library_train = encoder.fit_transform(levels[train_mask].reshape(-1, 1), y[train_mask]).ravel()
library_other = encoder.transform(levels[other_mask].reshape(-1, 1)).ravel()

report.show("levels in the 2008 calls", report.count(len(np.unique(levels[train_mask]))))
report.show("training calls encoded", report.count(int(train_mask.sum())))
report.show("other development calls encoded", report.count(int(other_mask.sum())))
report.show("largest difference on the training calls",
            report.score(float(np.max(np.abs(by_hand[train_mask] - library_train)))))
report.show("largest difference on the other calls",
            report.score(float(np.max(np.abs(by_hand[other_mask] - library_other)))))
