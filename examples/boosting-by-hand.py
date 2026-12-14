"""Boost 50 rounds of trees by hand and check them against HistGradientBoostingClassifier on the same calls and settings.

The calls are the first 2,000 development calls in file order. The columns are the numeric columns with fewer than
255 distinct values in that sample: with fewer values than the 255 bins, the library's bin edges are the midpoints of
neighbouring values, and the hand version cuts at the same places. Both models use 50 rounds, a learning rate of 0.1,
8 leaves and at least 20 calls per leaf, with no L2 penalty.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before numpy and scikit-learn)
import numpy as np

from lib import report
from lib.data import NUMERIC, TARGET, development_mask, load_calls
from lib.metrics import log_loss_by_hand
from lib.models import make_hgb
from lib.trees import boost_by_hand, boost_predict

ROUNDS = 50
LEARNING_RATE = 0.1
LEAVES = 8
MIN_ROWS = 20

df = load_calls()
dev = df[development_mask(df)].reset_index(drop=True)
sample = dev.iloc[:2000].reset_index(drop=True)
columns = [col for col in NUMERIC if sample[col].nunique() < 255]
X = sample[columns].to_numpy(dtype=float)
y = sample[TARGET].to_numpy(dtype=float)

report.show("calls", report.count(len(sample)))
report.show("numeric columns with fewer than 255 distinct values", ", ".join(columns))

model = boost_by_hand(X, y, ROUNDS, LEARNING_RATE, LEAVES, MIN_ROWS)
p_hand = boost_predict(model, X, ROUNDS)

library = make_hgb(max_iter=ROUNDS, learning_rate=LEARNING_RATE, max_leaf_nodes=LEAVES, min_samples_leaf=MIN_ROWS,
                   l2_regularization=0.0, max_bins=255)
library.fit(sample[columns], sample[TARGET])
p_library = library.predict_proba(sample[columns])[:, 1]

report.show("log loss at round 50, by hand", report.score(log_loss_by_hand(y, p_hand)))
report.show("log loss at round 50, HistGradientBoostingClassifier", report.score(log_loss_by_hand(y, p_library)))
report.show("largest difference between the two probabilities", report.score(np.max(np.abs(p_hand - p_library))))
report.show("calls whose probabilities differ at 3 dp",
            report.count(int(np.sum(np.round(p_hand, 3) != np.round(p_library, 3)))))
