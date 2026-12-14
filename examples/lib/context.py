"""Shared code for chapter 10: in-context learning, the pinned foundation model and the sizes it runs at.

The sizes are fixed here so every example and the recording use the same ones. `CONTEXT_ROWS` and `QUERY_ROWS` are the
comparison's sizes (recorded, see `recordings/tabicl-predictions.py`); `LIVE_CONTEXT_ROWS` and `LIVE_QUERY_ROWS` are the
live run's. The checkpoint is the one `examples/models.toml` pins, read from the offline cache.
"""
from lib import settings  # first: thread limits and warnings apply before numpy and scikit-learn load

import json
import tomllib
from pathlib import Path

import numpy as np

from lib import report
from lib.data import CATEGORICAL, NUMERIC
from lib.features import ordinal_codes
from lib.intervals import established, within_month_interval, within_month_paired
from lib.metrics import roc_auc_by_hand, within_month

CONTEXT_ROWS = 3000  # development calls the foundation model reads as its context (recorded)
QUERY_ROWS = 1000  # the first later calls in file order that it scores (recorded)
LIVE_CONTEXT_ROWS = 1000  # the live run's context: development calls before 2009-06
LIVE_QUERY_ROWS = 500  # the live run's queries: the first calls of 2009-06 in file order

BOOK = Path(__file__).resolve().parent.parent
MODELS_FILE = BOOK / "models.toml"
RECORDED_TABICL = BOOK / "data" / "recorded" / "tabicl-predictions"
TABICL_REPO = "jingang/TabICL"
TABICL_FILE = "tabicl-classifier-v2-20260212.ckpt"

# Checkpoints the book names and does not run, with the licence and the reason (chapter 10, the checkpoints section).
NAMED_CHECKPOINTS = {
    "Mitra-v2": {
        "repo": "autogluon/mitra-classifier-2",
        "licence": "Apache-2.0",
        "reason": "runs through AutoGluon 1.6.3, whose pins conflict with pandas 3 and scikit-learn 1.10, and its "
                  "published recipe fine-tunes on a CUDA GPU",
    },
    "TabPFN-2": {
        "repo": "Prior-Labs/TabPFN-v2-clf, Prior-Labs/TabPFN-v2-reg",
        "licence": "Prior Labs License 1.1",
        "reason": "Apache-2.0 plus a paragraph requiring attribution on related websites and documentation; not on "
                  "the book's list of licences; its package needs skrub below 0.11, against this book's 0.12.0",
    },
    "TabPFN-2.5": {
        "repo": "Prior-Labs/tabpfn_2_5",
        "licence": "TABPFN-2.5 Non-Commercial License",
        "reason": "its licence grants non-commercial and non-production use only; not on the book's list of licences",
    },
    "TabPFN-2.6": {
        "repo": "Prior-Labs/tabpfn_2_6",
        "licence": "TABPFN-2.6 Non-Commercial License",
        "reason": "its licence grants non-commercial and non-production use only, and its card says its outputs "
                  "cannot be used for any commercial or production purpose; not on the book's list of licences",
    },
    "TabPFN-3": {
        "repo": "Prior-Labs/tabpfn_3",
        "licence": "TABPFN-3 Non-Commercial License",
        "reason": "its licence grants non-commercial and non-production use only, and its card says its outputs "
                  "cannot be used for any commercial or production purpose; not on the book's list of licences",
    },
    "TabPFN-3.5": {
        "repo": "Prior-Labs/tabpfn_3_5",
        "licence": "TABPFN-3.5 Non-Commercial License",
        "reason": "its licence grants non-commercial and non-production use only; not on the book's list of licences",
    },
    "TabPFN-3.5-Fast": {
        "repo": "Prior-Labs/tabpfn_3_5",
        "licence": "TABPFN-3.5 Non-Commercial License",
        "reason": "its checkpoint sits in the TabPFN-3.5 repository under the same licence, which grants "
                  "non-commercial and non-production use only; not on the book's list of licences",
    },
}


def ordinal_frame(df):
    """Return the 19 honest columns as numbers: the numeric columns as they are, each category as its whole-number code.

    TabICLv2 reads codes, not categories (its inputs are numbers). The codes come from the category lists, so no
    row's label is used. Boosting and the logistic regression take the frames of `lib.data` instead.
    """
    return df[list(NUMERIC)].join(ordinal_codes(df, CATEGORICAL)).astype(float)


def pinned_model(repo):
    """Return the `examples/models.toml` entry of `repo`: its revision, licence and files with their sizes."""
    with open(MODELS_FILE, "rb") as handle:
        entries = tomllib.load(handle)["model"]
    for entry in entries:
        if entry["repo"] == repo:
            return entry
    raise KeyError(f"{repo} is not pinned in models.toml")


def tabicl_checkpoint():
    """Return the local path of the pinned TabICLv2 checkpoint, read from the offline cache (no download).

    The runtime sets `HF_HOME` and `HF_HUB_OFFLINE=1`; with `local_files_only=True` a missing file raises an error.
    """
    from huggingface_hub import hf_hub_download

    revision = pinned_model(TABICL_REPO)["revision"]
    return hf_hub_download(repo_id=TABICL_REPO, filename=TABICL_FILE, revision=revision, local_files_only=True)


def recorded_manifest():
    """Return the manifest of the recorded TabICLv2 predictions: script, model, sizes, threads, CPU and seconds."""
    return json.loads((RECORDED_TABICL / "manifest.json").read_text(encoding="utf-8"))


def recorded_predictions():
    """Return `(rows, probability)` of the recorded predictions: the file row of each query call, and its score."""
    import csv

    with open(RECORDED_TABICL / "predictions.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return (np.array([int(r["row"]) for r in rows]), np.array([float(r["probability"]) for r in rows]))


def context_positions(positions, size):
    """Return `size` positions drawn without replacement from `positions`, sorted, with the book's seed."""
    rng = np.random.default_rng(settings.SEED)
    return np.sort(rng.choice(np.asarray(positions), size=size, replace=False))


def knn_in_context(context, labels, query, k=5):
    """Return the subscribed probability of each query row: the share of its `k` nearest context rows that subscribed.

    The columns are standardised with the context's own means and standard deviations, then the Euclidean distance
    is taken. Nothing is fitted: the context rows are the model, which is what in-context learning means here.
    Ties at the `k`th neighbour go to the earlier context row.
    """
    context = np.asarray(context, dtype=float)
    query = np.asarray(query, dtype=float)
    mean, scale = context.mean(axis=0), context.std(axis=0)
    c = (context - mean) / scale
    q = (query - mean) / scale
    distance = np.sqrt(((q[:, None, :] - c[None, :, :]) ** 2).sum(axis=2))
    nearest = np.argsort(distance, axis=1, kind="stable")[:, :k]
    return np.asarray(labels, dtype=float)[nearest].mean(axis=1)


def print_within_month(label, y, score, month):
    """Print a within-month ROC AUC with its interval and the number of calls."""
    value = within_month(y, score, month, roc_auc_by_hand)
    low, high = within_month_interval(y, score, month, roc_auc_by_hand)
    report.show(label, f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)}; "
                       f"{report.count(len(y))} calls)")


def print_paired(label, y, first, second, month):
    """Print the within-month paired difference `first - second` with its interval and the verdict."""
    difference, low, high = within_month_paired(y, first, second, month, roc_auc_by_hand)
    # An end that rounds to 0.000 at three decimals would hide its sign, so such a line prints four decimals.
    digits = 4 if round(low, 3) == 0 or round(high, 3) == 0 else 3
    report.show(label, f"{difference:.{digits}f} (95% interval {low:.{digits}f} to {high:.{digits}f})")
    report.show("verdict", "established: the paired interval excludes 0" if established(low, high)
                else "tied: the paired interval includes 0")
