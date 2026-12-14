"""Searches over the settings of `make_hgb()`, counted in fits, and the comparisons that check their winners.

`SPACE` is the range the random and Bayesian searches draw from, and `GRID_30` is a fixed grid of thirty settings that is not drawn from `SPACE`: it has fewer values per setting, fixes two settings and takes two values outside its ranges. Every search scores a setting by `search_objective`: the mean ROC AUC of two search months, each fitted
on the calls before it. `FitCounter` counts every fit a search or a comparison makes, and keeps each evaluated
setting's score with the fit count at that point, so `print_budgets` can report the best score after 10, 20 and 30
settings. `month_scores` gives any model's scores on chosen forward months, and `month_mean` is the unweighted mean of
the per-month ROC AUC that the objective and the winner's curse both use.
"""
from lib import settings  # noqa: F401  (first, so thread limits and warnings apply before the libraries below)
import itertools

import numpy as np
import optuna

from lib import SEED, report
from lib.data import CATEGORICAL, NUMERIC, TARGET, development_mask, load_calls
from lib.intervals import established
from lib.leaks import _within_month_values, within_month_auc_interval, within_month_auc_paired, within_month_draws
from lib.metrics import roc_auc_by_hand, within_month
from lib.models import make_hgb
from lib.features import onehot_scaled_pipeline
from lib.linear import make_final_logistic
from lib.splits import forward_folds, later_rows

HONEST = list(NUMERIC) + list(CATEGORICAL)  # the 19 columns every model in chapter 7 reads
SEARCH_MONTHS = ["2009-05", "2009-06"]  # the folds the searches score; June's 715 calls count as much as May's 5,794
UNUSED_MONTHS = ["2009-03", "2009-04"]  # forward folds that no search scores; they check the winner
BUDGET_POINTS = (10, 20, 30)  # the numbers of settings after which the budget lines are printed
N_STARTUP = 10  # TPE's first trials are drawn at random; the trials after them are proposed by its model

# Each setting: (name, kind, low, high, log scale). Random search and TPE both draw from this space. Only `max_iter`
# is on a linear scale.
SPACE = (
    ("learning_rate", "float", 0.02, 0.3, True),
    ("max_leaf_nodes", "int", 4, 64, True),
    ("min_samples_leaf", "int", 5, 200, True),
    ("l2_regularization", "float", 0.001, 10.0, True),
    ("max_iter", "int", 50, 200, False),
)

# The grid is a different space from SPACE: three learning rates, two leaf limits and five minimum rows per leaf.
# `itertools.product` over sorted lists gives the same order on every run.
GRID_30 = [
    {"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": rows, "max_iter": 100, "l2_regularization": 0.0}
    for lr, leaves, rows in itertools.product([0.03, 0.1, 0.3], [8, 31], [10, 40, 100, 200, 400])
]


def load_development():
    """Return `(X, y, months)` for the development calls: the 19 honest columns, the labels and the `call_month` labels.

    The rows are in file order, and every function of this module takes positions in that order.
    """
    df = load_calls()
    dev = df[development_mask(df)].reset_index(drop=True)
    return dev[HONEST], dev[TARGET].to_numpy(), dev["call_month"].to_numpy()


def _draw(rng, kind, low, high, log):
    """Return one value of one `SPACE` entry, drawn from `rng`, on the log scale when `log` is true.

    A log-scale integer is drawn as Optuna draws it: the log range is widened by half a step at each end, and the value
    is rounded, so the end values get as much weight as the others.
    """
    if log and kind == "int":
        value = np.exp(rng.uniform(np.log(low - 0.5), np.log(high + 0.5)))
        return int(min(max(np.round(value), low), high))
    if log:
        value = np.exp(rng.uniform(np.log(low), np.log(high)))
    else:
        value = rng.uniform(low, high + 1)  # the upper end is reached by the floor below
    if kind == "int":
        return int(min(max(np.floor(value), low), high))
    return float(value)


def random_settings(n, seed=SEED):
    """Return `n` settings drawn from `SPACE` with `numpy.random.default_rng(seed)`, in a fixed order.

    Each setting draws its five values in the order of `SPACE`, so the list is the same on every run.
    """
    rng = np.random.default_rng(seed)
    return [{name: _draw(rng, kind, low, high, log) for name, kind, low, high, log in SPACE} for _ in range(n)]


def _suggest(trial):
    """Return the settings that one Optuna trial suggests, named as `make_hgb()` takes them."""
    chosen = {}
    for name, kind, low, high, log in SPACE:
        if kind == "float":
            chosen[name] = trial.suggest_float(name, low, high, log=log)
        else:
            chosen[name] = trial.suggest_int(name, low, high, log=log)
    return chosen


def optuna_study(seed=SEED):
    """Return an empty Optuna study that maximises, with TPE seeded by `seed`. Run it with `n_jobs=1`.

    Optuna's per-trial log lines carry the time they were written, so they are turned off here.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=N_STARTUP)  # random trials before TPE starts
    return optuna.create_study(direction="maximize", sampler=sampler)


class FitCounter:
    """Counts the fits a search or a comparison makes, and keeps each evaluated setting's score with the count so far.

    `history` holds one `(score, fits so far, search-month scores)` entry per evaluated setting, in evaluation order.
    """

    def __init__(self):
        self.fits = 0
        self.history = []


def month_scores(make_model, data, valid_months, counter):
    """Fit a fresh `make_model()` on the calls before each of `valid_months`, and return its scores on those months.

    The result is `(y, months, scores)` for the calls of `valid_months`, in file order. Each fold is one month, and each
    fit adds one to `counter`. `make_model()` returns an unfitted model with `fit` and `predict_proba`.
    """
    X, y, months = data
    rows, parts = [], []
    for train, valid in forward_folds(months, valid_months):
        model = make_model()
        model.fit(X.iloc[train], y[train])
        counter.fits += 1
        rows.append(valid)
        parts.append(model.predict_proba(X.iloc[valid])[:, 1])
    rows = np.concatenate(rows)
    order = np.argsort(rows, kind="stable")  # the folds come in month order; this puts each score back on its row
    keep = np.sort(rows)
    return y[keep], months[keep], np.concatenate(parts)[order]


def month_mean(y, score, month):
    """Return the mean ROC AUC of the months, each month one value, the months taken in sorted order.

    Unlike `lib.metrics.within_month`, a month of 715 calls counts as much as a month of 5,794. The search objective and
    the winner's curse use this form, because each search month is one fold of the objective.
    """
    months = sorted(set(month))
    return float(np.mean([roc_auc_by_hand(y[month == m], score[month == m]) for m in months]))


def search_objective(chosen, data, counter):
    """Return the objective of `make_hgb(**chosen)`: its mean ROC AUC over the two search months, two fits.

    The value is appended to `counter.history`, with the fit count after it and the pooled search-month scores, so the
    budgets can be read off later and the best setting's predictions need no refit.
    """
    y, months, scores = month_scores(lambda: make_hgb(**chosen), data, SEARCH_MONTHS, counter)
    value = month_mean(y, scores, months)
    counter.history.append((value, counter.fits, scores))
    return value


def run_grid(data, counter, grid=GRID_30):
    """Evaluate each setting of `grid` in order, and return their objective values in that order."""
    return [search_objective(chosen, data, counter) for chosen in grid]


def run_random(data, counter, n=30, seed=SEED):
    """Evaluate `n` settings from `random_settings(n, seed)` in order, and return their objective values."""
    return [search_objective(chosen, data, counter) for chosen in random_settings(n, seed)]


def run_tpe(data, counter, study, n=30):
    """Run `n` TPE trials on `study`, one at a time, and return the study; the scores are in `counter.history`."""
    study.optimize(lambda trial: search_objective(_suggest(trial), data, counter), n_trials=n, n_jobs=1)
    return study


def best_after(counter, k):
    """Return `(best score, fits)` over the first `k` evaluated settings. The earliest setting wins a tie."""
    best = None
    for score, _, _ in counter.history[:k]:
        if best is None or score > best:
            best = score
    return best, counter.history[k - 1][1]


def best_scores(counter, study):
    """Return the search-month scores of the study's best trial. Trial numbers are the history's positions (TPE runs
    alone in `counter`, one trial at a time)."""
    return counter.history[study.best_trial.number][2]


def within_draws(y, month):
    """Return the within-month resamples of `y` by `month` at the book's standard count, for the intervals on these calls.

    Every interval printed on the same calls takes the same draws, so their resamples match.
    """
    return within_month_draws(y, month, n=settings.BOOTSTRAP)


def print_within(label, y, month, score, draws):
    """Print a within-month ROC AUC of `score` on the calls of `month`, with its interval and the count of calls.

    `draws` comes from `within_draws` on the same calls.
    """
    value = within_month(y, score, month, roc_auc_by_hand)
    low, high = within_month_auc_interval(y, score, month, draws=draws)
    report.show(label, f"{report.score(value)} (95% interval {report.score(low)} to {report.score(high)}; "
                       f"{report.count(len(y))} calls)")


def print_paired(label, y, month, first, second, draws):
    """Print the within-month paired difference `first - second` with its interval, the count and the verdict.

    `draws` comes from `within_draws` on the same calls.
    """
    difference, low, high = within_month_auc_paired(y, first, second, month, draws=draws)
    # An end that rounds to 0.000 would hide its sign, so such a line prints four decimals.
    digits = 4 if round(low, 3) == 0 or round(high, 3) == 0 else 3
    report.show(label, f"{difference:.{digits}f} (95% interval {low:.{digits}f} to {high:.{digits}f}; "
                       f"{report.count(len(y))} calls)")
    report.show("verdict", "established: the paired interval excludes 0" if established(low, high)
                else "no difference that this data can show: the paired interval includes 0")
    return difference, low, high


def print_trials(study, counter):
    """Print the winning trial counted from 1, whether it was a random startup trial, and the best score TPE proposed.

    Optuna numbers trials from 0, so the printed number is `best_trial.number + 1`. The first `N_STARTUP` trials are
    drawn at random, and the trials after them are proposed by TPE's model.
    """
    number = study.best_trial.number
    last = len(study.trials)
    proposed = [score for score, _, _ in counter.history[N_STARTUP:last]]
    report.show("best trial, counted from 1", str(number + 1))
    report.show("best trial was a random startup trial", "yes" if number < N_STARTUP else "no, TPE proposed it")
    report.show(f"best TPE-proposed score (trials {N_STARTUP + 1} to {last}, counted from 1)",
                report.score(max(proposed)))


def print_budgets(name, counter):
    """Print the best objective after each of `BUDGET_POINTS` settings, with the fits made by then."""
    for k in BUDGET_POINTS:
        best, fits = best_after(counter, k)
        report.show(f"{name}, best of {k} settings (mean search-fold ROC AUC)", f"{report.score(best)} at {fits} fits")


def winner_settings(study):
    """Return the settings of the study's best trial (the lowest trial number on a tie), as `make_hgb()` takes them."""
    return dict(study.best_trial.params)


def format_settings(chosen):
    """Return one setting as a line, its names sorted and its values to four significant figures."""
    return ", ".join(f"{name}={chosen[name]:.4g}" for name in sorted(chosen))


def print_carried(difference, low, high, chosen):
    """Print the carry-forward rule and the model it carries, from the winner's paired difference to the logistic.

    The winner is carried only when it beats the logistic regression by an established paired difference, so a tie
    carries the logistic regression. Returns the name of the carried model.
    """
    report.show("carry-forward rule", "boosting is carried only if the winner beats the logistic regression by an "
                                      "established paired difference on the unused months; a tie carries the logistic "
                                      "regression")
    carried = "tuned boosting, with the winner's settings" if established(low, high) and difference > 0 \
        else "final logistic regression"
    report.show("carried model", carried)
    report.show("note on the logistic penalty", "FINAL_ALPHA was chosen on calls that include the unused months, so "
                                                "the logistic regression is not unselected on them")
    return carried


def refit_on_development(make_model, data, counter):
    """Fit `make_model()` on all development calls, add one to the counter, and return the fitted model."""
    X, y, _ = data
    counter.fits += 1
    return make_model().fit(X, y)


def make_default_logistic():
    """Return the logistic regression of `make_final_logistic()`'s pipeline at scikit-learn's default penalty, 1.0.

    The penalty `FINAL_ALPHA` was chosen on all four forward folds, so this row is the one no selection touched.
    """
    return onehot_scaled_pipeline(NUMERIC, CATEGORICAL, alpha=1.0, spline_column="age")


def unused_scores(winner, data, counter):
    """Return `(y, months, winner, defaults, logistic, default logistic)` on the unused months, each fitted on earlier calls.

    Eight fits: the winner's settings, `make_hgb()`'s defaults, and two logistic regressions, two fits each.
    """
    _, _, s_winner = month_scores(lambda: make_hgb(**winner), data, UNUSED_MONTHS, counter)
    _, _, s_defaults = month_scores(make_hgb, data, UNUSED_MONTHS, counter)
    y_u, m_u, s_logistic = month_scores(make_final_logistic, data, UNUSED_MONTHS, counter)
    _, _, s_default_logistic = month_scores(make_default_logistic, data, UNUSED_MONTHS, counter)
    return y_u, m_u, s_winner, s_defaults, s_logistic, s_default_logistic


def _curse_values(y, score, draws):
    """Return, for each resample of `draws`, the equal-month mean of the within-month ROC AUC of `score`."""
    groups, blocks = draws
    return np.mean([_within_month_values(y, score, [rows], [block]) for rows, block in zip(groups, blocks)], axis=0)


def print_curse(winner, search, unused, search_draws, unused_draws):
    """Print the winner's curse with its interval, the gaps, and the unused-month scores.

    `search` is `(y, months, winner scores, defaults scores)` on the search months, and `unused` is the output of
    `unused_scores`. The gaps use the equal-month mean on both sides, so they compare alike. The interval resamples the
    calls within each month, with the same draws for the winner and the defaults, and it is one search with one seed.
    """
    y_s, m_s, w_s, d_s = search
    y_u, m_u, s_winner, s_defaults, _, _ = unused
    winner_search = month_mean(y_s, w_s, m_s)
    defaults_search = month_mean(y_s, d_s, m_s)
    gap_winner = winner_search - month_mean(y_u, s_winner, m_u)
    gap_defaults = defaults_search - month_mean(y_u, s_defaults, m_u)
    gap_values = (_curse_values(y_s, w_s, search_draws) - _curse_values(y_u, s_winner, unused_draws)) \
        - (_curse_values(y_s, d_s, search_draws) - _curse_values(y_u, s_defaults, unused_draws))
    low, high = np.percentile(gap_values, [2.5, 97.5])
    report.show("winner settings", format_settings(winner))
    report.show("winner, mean search-fold ROC AUC", report.score(winner_search))
    report.show("defaults, mean search-fold ROC AUC", report.score(defaults_search))
    report.show("winner, search minus unused months", report.score(gap_winner))
    report.show("defaults, search minus unused months", report.score(gap_defaults))
    report.show("curse measure, winner's gap minus defaults' gap",
                f"{report.score(gap_winner - gap_defaults)} (95% interval {report.score(low)} to {report.score(high)}; "
                f"resampled within each month)")
    report.show("scope of the curse interval", "one search with one seed; the calls are resampled, the search is not")
    print_within("winner, unused months 2009-03 and 2009-04, within-month ROC AUC", y_u, m_u, s_winner, unused_draws)
    print_within("defaults, same months, within-month ROC AUC", y_u, m_u, s_defaults, unused_draws)


def later_scores(winner, data, counter):
    """Refit the winner and two logistic regressions on all development calls (three fits) and score the later calls.

    Returns `(y, months, winner, logistic, default logistic)` scores for the later calls of `later_rows(..., "winners-curse")`.
    """
    later = later_rows(load_calls(), "winners-curse").reset_index(drop=True)
    X_later = later[HONEST]
    s_winner = refit_on_development(lambda: make_hgb(**winner), data, counter).predict_proba(X_later)[:, 1]
    s_logistic = refit_on_development(make_final_logistic, data, counter).predict_proba(X_later)[:, 1]
    s_default_logistic = refit_on_development(make_default_logistic, data, counter).predict_proba(X_later)[:, 1]
    return later[TARGET].to_numpy(), later["call_month"].to_numpy(), s_winner, s_logistic, s_default_logistic
