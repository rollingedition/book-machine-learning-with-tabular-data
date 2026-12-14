"""Check a TPE search's best setting on two forward months that no search scored, against the defaults and the logistic regression.

The search keeps the setting that scored best on its own two months, so that score tends to run high. The example prints the curse measure as a gap, the winner's search-minus-unused difference less the defaults', with the interval for that gap. The unused months are
March and April 2009. The curse measure is the winner's gap between search and unused months minus the defaults' gap,
and the defaults were never chosen. The paired difference from the logistic regression applies the carry-forward rule.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before the libraries below)
from lib import report
from lib.leaks import within_month_draws
from lib.models import make_hgb
from lib.search import (SEARCH_MONTHS, FitCounter, best_scores, later_scores, load_development, month_scores,
                        optuna_study, print_carried, print_curse, print_paired, print_trials, print_within,
                        run_tpe, unused_scores, winner_settings)

data = load_development()
counter = FitCounter()
study = run_tpe(data, counter, optuna_study(), n=30)  # 60 fits
winner = winner_settings(study)
y_s, m_s, defaults = month_scores(make_hgb, data, SEARCH_MONTHS, counter)  # 2 fits
unused = unused_scores(winner, data, counter)  # 8 fits
y_u, m_u, s_winner, _, s_logistic, s_default_logistic = unused
search_draws = within_month_draws(y_s, m_s, n=settings.BOOTSTRAP)  # one set of resamples per set of calls
unused_draws = within_month_draws(y_u, m_u, n=settings.BOOTSTRAP)
report.show("bootstrap resamples per interval", str(settings.BOOTSTRAP))
print_trials(study, counter)
print_curse(winner, (y_s, m_s, best_scores(counter, study), defaults), unused, search_draws, unused_draws)
print_within("final logistic regression, same months, within-month ROC AUC", y_u, m_u, s_logistic, unused_draws)
print_within("logistic regression, alpha 1.0 (not chosen on these calls), same months, within-month ROC AUC",
             y_u, m_u, s_default_logistic, unused_draws)
difference, low, high = print_paired("winner minus final logistic regression, unused months", y_u, m_u,
                                     s_winner, s_logistic, unused_draws)
print_paired("winner minus logistic regression, alpha 1.0 (not chosen on these calls), unused months", y_u, m_u,
             s_winner, s_default_logistic, unused_draws)
print_carried(difference, low, high, winner)
y_later, m_later, s_later_winner, s_later_logistic, s_later_default = later_scores(winner, data, counter)  # 3 fits
later_draws = within_month_draws(y_later, m_later, n=settings.BOOTSTRAP)
print_within("later calls, winner refitted on all development calls (not like-for-like with the search means)",
             y_later, m_later, s_later_winner, later_draws)
print_within("later calls, final logistic regression refitted on all development calls", y_later, m_later,
             s_later_logistic, later_draws)
print_within("later calls, logistic regression, alpha 1.0 (not chosen on these calls), refitted on all development calls",
             y_later, m_later, s_later_default, later_draws)
print_paired("later calls, winner minus final logistic regression", y_later, m_later, s_later_winner,
             s_later_logistic, later_draws)
print_paired("later calls, winner minus logistic regression, alpha 1.0 (not chosen on these calls)", y_later, m_later,
             s_later_winner, s_later_default, later_draws)
report.show("fits, whole example", str(counter.fits))
