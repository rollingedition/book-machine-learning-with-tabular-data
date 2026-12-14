"""List the honest columns by the dtype they load with, and check the text columns the way pandas 3 reports them.

Pandas 3 stores text in a `str` dtype rather than `object`; a check for `object` still selects it but warns. The example prints the
columns of each dtype, the columns `select_dtypes("object")` returns (with the warning pandas 3 raises for it), and then
converts one column itself to show what a text column becomes.
"""
from lib import settings  # noqa: F401  (first: thread limits and warnings apply before pandas loads)
import warnings

import pandas as pd

from lib import report
from lib.data import CATEGORICAL, NUMERIC, development_mask, load_calls

df = load_calls()
dev = df[development_mask(df)]
honest = list(NUMERIC) + list(CATEGORICAL)

by_dtype = {}
for column in honest:
    by_dtype.setdefault(str(dev[column].dtype), []).append(column)
for dtype_name in sorted(by_dtype):
    report.show(f"honest columns with dtype {dtype_name}", ", ".join(sorted(by_dtype[dtype_name])))

# Passing "object" also selects `str` columns, and pandas 3 warns about it. The warning is caught here so its class
# can be printed; the selection itself is the thing to see.
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    object_columns = dev.select_dtypes(include="object").columns.tolist()
report.show("select_dtypes('object') returns", ", ".join(object_columns))
report.show("warning from that call", caught[0].category.__name__)

# The check that finds text columns in pandas 3 names the `str` dtype.
text_columns = dev.select_dtypes(include="str").columns.tolist()
report.show("select_dtypes('str') returns", ", ".join(text_columns))

# A column of text that this example converts itself: its dtype is `str`, not `object`.
job_text = dev["job"].astype(str)
report.show("dtype of a column converted to text", str(job_text.dtype))
assert job_text.dtype != object, "pandas 3 gives text the str dtype"

# The categorical list of the book is the list of honest columns that load as `category`.
loaded_as_category = sorted(c for c in honest if isinstance(dev[c].dtype, pd.CategoricalDtype))
assert loaded_as_category == sorted(CATEGORICAL), "the categorical columns differ from CATEGORICAL"
report.show("honest columns (numeric and categorical)", report.count(len(honest)))
