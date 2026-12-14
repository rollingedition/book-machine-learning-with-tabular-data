"""Score the thirty settings of the grid in sorted order, and print the best score after 10, 20 and 30 of them.

Each setting is scored on the two search months, so the grid costs two fits a setting and sixty fits in all. The grid
is a smaller space than the random and Bayesian searches, so its best setting is read against theirs.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before the libraries below)
from lib import report
from lib.search import FitCounter, load_development, print_budgets, run_grid

data = load_development()
counter = FitCounter()
run_grid(data, counter)  # the grid's settings, in the order GRID_30 lists them
print_budgets("grid", counter)
report.show("settings scored", str(len(counter.history)))
report.show("fits, whole search", str(counter.fits))
