"""Settings shared by every example: thread counts, seeds, and the library options the book uses.

Importing this module (through `from lib import settings`, or any other lib module) does four things before any
numerical library is used:

- It limits the BLAS and OpenMP thread pools to THREADS, so sums come out in the same order on any machine.
- It turns future and deprecation warnings, and warnings from the libraries the book uses, into errors. An example
  that warns fails; the fix is a current call, not a filter.
- It asks OpenMP's idle threads to sleep rather than spin while they wait for work. A spinning thread keeps a
  processor busy, so on a machine that runs other work at the same time an example could take many times as long.
  The results are the same either way.
- The kit has already seeded Python's `random` and numpy's global generator with SEED. Each library's option
  dictionary below sets that library's own seed to SEED too.

The dictionaries are the only place these options are written. An example that needs one of them copies it with
`**`, for example `LGBMClassifier(**settings.LGBM)`, so no example repeats a thread count or a seed.
"""
import os
import warnings

# Set before any library that uses OpenMP loads (scikit-learn, LightGBM, XGBoost and torch all do): the OpenMP
# runtime reads this once, when it starts.
os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

from threadpoolctl import threadpool_limits  # noqa: E402  (after the line above, on purpose)

from lib import SEED, THREADS

# Bootstrap resamples for every interval in the book.
BOOTSTRAP = 2000

# The call budget: the share of calls the team can make, the top tenth.
BUDGET = 0.10

# scikit-learn's HistGradientBoostingClassifier. Early stopping is off: it is on by default above 10,000 training
# rows, and then the model stops itself on a split the reader cannot see. Chapter 6 says why the book turns it off.
HGB = {
    "random_state": SEED,
    "early_stopping": False,
    "categorical_features": "from_dtype",
}

# LightGBM. `deterministic` and `force_row_wise` make the same bits come out at any thread count.
LGBM = {
    "num_threads": THREADS,
    "deterministic": True,
    "force_row_wise": True,
    "seed": SEED,
}

# XGBoost. The histogram method is the one that is the same on every thread count the book uses.
XGB = {
    "n_jobs": THREADS,
    "tree_method": "hist",
    "random_state": SEED,
}

# CatBoost. It may not write files into the example's folder, and it is quiet.
CATBOOST = {
    "thread_count": THREADS,
    "random_seed": SEED,
    "allow_writing_files": False,
    "verbose": False,
}

# TabICLv2, the foundation model of chapter 10. It never downloads a checkpoint: the pinned one is read from the
# offline cache.
TABICL = {
    "n_jobs": THREADS,
    "random_state": SEED,
    "device": "cpu",
    "allow_auto_download": False,
}


def limit_threads():
    """Limit the BLAS and OpenMP thread pools to THREADS and return the limit.

    The caller keeps the returned object alive: the limit ends when that object is restored or garbage collected.
    The module keeps it in `_BLAS_LIMIT` below, so the limit lasts for the whole run.
    """
    return threadpool_limits(limits=THREADS)


def limit_torch():
    """Set torch to THREADS threads and seed it with SEED.

    torch is imported here, not at the top of this module: only chapter 10's example uses it, and importing torch
    takes time every other example would pay for. `import tabicl` alone does not change torch's thread count, so the
    example calls this function itself.
    """
    import torch

    torch.set_num_threads(THREADS)
    torch.manual_seed(SEED)


def _turn_warnings_into_errors():
    """Make future and deprecation warnings, and warnings raised by the book's libraries, into errors.

    Python shows some warnings once and hides deprecation warnings from libraries, and carries on, so a book example could print a deprecation and still look right.
    Making it an error stops the example instead. The module filter matches the module that raised the warning;
    most libraries raise their own warnings from their own modules, so the filter covers them.
    """
    warnings.simplefilter("error", FutureWarning)
    warnings.simplefilter("error", DeprecationWarning)
    warnings.filterwarnings(
        "error",
        module=r"(sklearn|lightgbm|xgboost|catboost|skrub|optuna|tabicl)(\.|$)",
    )


# Applied at import, and kept for the whole run.
_BLAS_LIMIT = limit_threads()
_turn_warnings_into_errors()
