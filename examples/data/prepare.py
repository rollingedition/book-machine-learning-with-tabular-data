"""Prepare the bank-marketing calls table from UCI's pinned archive.

Reads bank-additional-full.csv from the archive (a zip that holds a zip), checks the archive's SHA-256 and the CSV's,
renames the columns, reconstructs the year and the calendar month of each call, plants the three leak columns from a
fixed seed, and writes one Parquet file. Nothing else from the archive is written.

Usage: python -I prepare.py ARCHIVE.zip OUT.parquet

The archive is read with the standard library only. Its contents are data: nothing in it is executed.
Rerunning the script on the same archive gives the same file bytes.
"""
import hashlib
import io
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PREP_VERSION = "2"
ARCHIVE_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
INNER = "bank-additional.zip"
CSV = "bank-additional/bank-additional-full.csv"
CSV_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
ROWS = 41188
FIRST_YEAR = 2008
FIRST_LATER_MONTH = "2009-07"  # development calls are the months before this one
SEED = 20261213
MONTH_NUMBERS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
ECON = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "nr.employed"]

# Column order is the order of the data card's column table.
COLUMN_ORDER = [
    "age", "job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week",
    "campaign", "pdays", "previous", "poutcome", "emp_var_rate", "cons_price_idx", "cons_conf_idx",
    "euribor3m", "nr_employed", "duration", "subscribed", "call_month",
    "planted_followup_code", "planted_account_opened_30d", "planted_export_batch",
]
CATEGORY_ORDER = {
    "month": ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
    "day_of_week": ["mon", "tue", "wed", "thu", "fri"],
    "default": ["no", "yes", "unknown"],
    "housing": ["no", "yes", "unknown"],
    "loan": ["no", "yes", "unknown"],
    "contact": ["cellular", "telephone"],
    "poutcome": ["failure", "nonexistent", "success"],
    "planted_followup_code": ["docs_sent", "callback_booked", "no_followup"],
    "planted_export_batch": ["batch_a", "batch_b"],
}
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "day_of_week",
               "poutcome", "planted_followup_code", "planted_export_batch"]


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_csv(archive_path):
    with open(archive_path, "rb") as f:
        raw = f.read()
    if sha256(raw) != ARCHIVE_SHA256:
        raise SystemExit("archive SHA-256 differs from the pinned value")
    inner = zipfile.ZipFile(io.BytesIO(raw)).read(INNER)
    data = zipfile.ZipFile(io.BytesIO(inner)).read(CSV)
    if sha256(data) != CSV_SHA256:
        raise SystemExit("CSV SHA-256 differs from the pinned value")
    return pd.read_csv(io.BytesIO(data), sep=";")


def reconstruct_months(df):
    """The file has no year. Its rows are in date order (May 2008 to November 2010) and the month wraps from
    December to March. The year goes up by one at each row whose month number is lower than the previous row's."""
    month_num = df["month"].map(MONTH_NUMBERS)
    if month_num.isna().any():
        raise SystemExit("unknown month name")
    month_num = month_num.astype("int64")
    year = FIRST_YEAR + (month_num.diff() < 0).cumsum().astype("int64")
    call_month = year.astype(str) + "-" + month_num.map("{:02d}".format)
    # Check: the four non-daily economic columns take one combination per reconstructed month, and different
    # months take different combinations.
    combo = df[ECON].astype(str).agg("|".join, axis=1)
    per_month = combo.groupby(call_month).nunique()
    if (per_month != 1).any():
        raise SystemExit("an economic combination spans more than one reconstructed month")
    if combo.nunique() != call_month.nunique():
        raise SystemExit("two reconstructed months share an economic combination")
    return call_month


def plant_columns(df, call_month):
    """Three planted leak columns, from the label and the reconstructed month, with a fixed generator. The four
    uniform draws are taken over all rows in file order, one array per draw, in the order u1..u4."""
    n = len(df)
    rng = np.random.default_rng(SEED)
    u1, u2, u3, u4 = (rng.random(n) for _ in range(4))
    y = df["subscribed"].to_numpy() == 1

    docs = (y & (u1 < 0.85)) | (~y & (u1 < 0.02))
    callback = ~docs & (u2 < 0.3)
    followup = np.where(docs, "docs_sent", np.where(callback, "callback_booked", "no_followup"))

    opened = np.where(y, u3 < 0.90, u3 < 0.03).astype("int64")

    later = (call_month >= FIRST_LATER_MONTH).to_numpy()
    batch_a = np.where(later, u4 >= 0.97, u4 < 0.97)
    batch = np.where(batch_a, "batch_a", "batch_b")

    df["planted_followup_code"] = followup
    df["planted_account_opened_30d"] = opened
    df["planted_export_batch"] = batch


def main(archive_path, out_path):
    df = read_csv(archive_path)
    if len(df) != ROWS:
        raise SystemExit(f"expected {ROWS} rows, found {len(df)}")
    duplicates = int(df.duplicated().sum())

    call_month = reconstruct_months(df)

    df = df.rename(columns={c: c.replace(".", "_") for c in df.columns})
    df = df.rename(columns={"y": "subscribed"})
    df["subscribed"] = (df["subscribed"] == "yes").astype("int64")
    df["call_month"] = call_month.to_numpy()
    plant_columns(df, call_month)

    for col in CATEGORICAL:
        if col in CATEGORY_ORDER:
            cats = pd.Categorical(df[col], categories=CATEGORY_ORDER[col])
            if cats.isna().any():
                raise SystemExit(f"a value of {col} is outside its listed levels")
            df[col] = cats
        else:
            df[col] = pd.Categorical(df[col])
    df = df[COLUMN_ORDER]

    table = pa.Table.from_pandas(df, preserve_index=False)
    metadata = {
        b"source": b"UCI Bank Marketing, bank-additional-full.csv (UCI id 222), with social and economic context",
        b"licence": b"CC BY 4.0 (UCI statement); see the data card",
        b"prep_script_version": PREP_VERSION.encode(),
        b"archive_sha256": ARCHIVE_SHA256.encode(),
        b"csv_sha256": CSV_SHA256.encode(),
        b"planted_seed": str(SEED).encode(),
        b"rows": str(len(df)).encode(),
    }
    table = table.replace_schema_metadata({**(table.schema.metadata or {}), **metadata})
    pq.write_table(table, out_path)

    later = int((call_month >= FIRST_LATER_MONTH).sum())
    print("rows", len(df), "development", len(df) - later, "later", later)
    print("months", call_month.nunique(), "duplicates", duplicates,
          "subscribed", round(float(df["subscribed"].mean()), 3))
    print("columns", len(df.columns))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
