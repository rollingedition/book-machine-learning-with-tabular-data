"""Write skrub's table report for the development calls, then print a few facts about the table itself.

The report is a large HTML file. Its text changes from one write to the next (report id, element ids, timestamp), so
this example prints no part of it and does not hash it. It writes the report into a temporary folder that is removed
when the example ends, and prints only the row count and the column counts by kind, which the table fixes.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before skrub loads)
import tempfile
from pathlib import Path

import pandas as pd
import skrub

from lib import report
from lib.data import development_mask, load_calls

df = load_calls()
dev = df[development_mask(df)]

# verbose=0 stops skrub from printing its progress lines; they are not part of the report.
with tempfile.TemporaryDirectory() as folder:
    skrub.TableReport(dev, verbose=0).write_html(Path(folder) / "table-report.html")
    written = (Path(folder) / "table-report.html").stat().st_size > 0
assert written, "the report file is empty"

# Kinds come from the dtype the file loads with: numbers, categories, or text (pandas 3's `str`).
kinds = {"numbers": [], "categories": [], "text": []}
for column, dtype in dev.dtypes.items():
    if isinstance(dtype, pd.CategoricalDtype):
        kinds["categories"].append(column)
    elif pd.api.types.is_numeric_dtype(dtype):
        kinds["numbers"].append(column)
    else:
        kinds["text"].append(column)

report.show("development calls (rows)", report.count(len(dev)))
report.show("columns in the table", report.count(dev.shape[1]))
for kind in sorted(kinds):
    report.show(f"columns that are {kind}", report.count(len(kinds[kind])))
