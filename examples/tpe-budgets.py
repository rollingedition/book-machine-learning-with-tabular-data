"""Run thirty Optuna trials with TPE, one at a time, and print the best score after 10, 20 and 30 of them.

TPE chooses each setting from the scores of the settings before it, so the search is sequential, and its sampler is
seeded so the trials repeat. Each trial costs two fits, so the search costs sixty fits. The first ten trials are drawn at
random, before TPE's model starts to propose settings.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before the libraries below)
from lib import report
from lib.search import (FitCounter, format_settings, load_development, optuna_study, print_budgets, print_trials,
                        run_tpe, winner_settings)

data = load_development()
counter = FitCounter()
study = run_tpe(data, counter, optuna_study(), n=30)
print_budgets("TPE", counter)
print_trials(study, counter)
report.show("best settings", format_settings(winner_settings(study)))
report.show("fits, whole search", str(counter.fits))
