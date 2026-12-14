"""Score thirty settings drawn at random from the search space, and print the best score after 10, 20 and 30 of them.

The draws come from `random_settings` with a fixed seed, so the same thirty settings come out on every run. Each setting
costs two fits, so the search costs sixty fits, the same as the grid in `grid-budgets`.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before the libraries below)
from lib import report
from lib.search import FitCounter, load_development, print_budgets, run_random

data = load_development()
counter = FitCounter()
run_random(data, counter, n=30)  # thirty draws from SPACE, in the order random_settings gives them
print_budgets("random search", counter)
report.show("settings scored", str(len(counter.history)))
report.show("fits, whole search", str(counter.fits))
