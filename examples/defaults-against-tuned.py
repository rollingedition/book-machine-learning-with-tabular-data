"""Score make_hgb() with its default settings, the best TPE setting and the final logistic regression on the two search months.

The tuned row is the best trial of a thirty-trial TPE search, scored on the same months as the other two rows, so each
paired difference is read on the same calls. The logistic regression is the simpler model that tuning has to beat.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before the libraries below)
from lib import report
from lib.leaks import within_month_draws
from lib.linear import make_final_logistic
from lib.models import make_hgb
from lib.search import (SEARCH_MONTHS, FitCounter, best_scores, format_settings, load_development, make_default_logistic,
                        month_scores, optuna_study, print_paired, print_within, run_tpe, winner_settings)

data = load_development()
counter = FitCounter()
y, months, defaults = month_scores(make_hgb, data, SEARCH_MONTHS, counter)  # 2 fits
study = run_tpe(data, counter, optuna_study(), n=30)  # 60 fits
tuned = best_scores(counter, study)  # the best trial's scores, kept from its own search fit
_, _, logistic = month_scores(make_final_logistic, data, SEARCH_MONTHS, counter)  # 2 fits
_, _, default_logistic = month_scores(make_default_logistic, data, SEARCH_MONTHS, counter)  # 2 fits
draws = within_month_draws(y, months, n=settings.BOOTSTRAP)  # one set of resamples shared by every line below
report.show("bootstrap resamples per interval", str(settings.BOOTSTRAP))
report.show("tuned settings", format_settings(winner_settings(study)))
print_within("defaults, within-month ROC AUC on the search months", y, months, defaults, draws)
print_within("tuned, within-month ROC AUC on the search months", y, months, tuned, draws)
print_within("final logistic regression, within-month ROC AUC on the search months", y, months, logistic, draws)
print_paired("tuned minus defaults", y, months, tuned, defaults, draws)
print_within("logistic regression, alpha 1.0 (not chosen on these calls), within-month ROC AUC on the search months",
             y, months, default_logistic, draws)
print_paired("tuned minus final logistic regression", y, months, tuned, logistic, draws)
print_paired("tuned minus logistic regression, alpha 1.0 (not chosen on these calls)", y, months, tuned,
             default_logistic, draws)
report.show("fits, whole example", str(counter.fits))
