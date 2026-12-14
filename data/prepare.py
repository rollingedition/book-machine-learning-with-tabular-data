"""Prepare the bank-marketing calls table from UCI's pinned archive.

Reads bank-additional-full.csv from the archive (a zip of zips), checks the archive's SHA-256 and the CSV's, adds the
reconstructed year and month index, and writes Parquet. Nothing else from the archive is written.

Usage: python -I prepare.py ARCHIVE.zip OUT.parquet

The archive is read with the standard library only. Its contents are data: nothing in it is executed.
"""
import hashlib
import io
import sys
import zipfile

import pandas as pd

ARCHIVE_SHA256 = "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4"
INNER = "bank-additional.zip"
CSV = "bank-additional/bank-additional-full.csv"
CSV_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
ROWS = 41188
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
ECON = ["emp.var.rate", "cons.price.idx", "cons.conf.idx", "nr.employed"]
FIRST_YEAR = 2008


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


def main(archive_path, out_path):
    df = read_csv(archive_path)
    if len(df) != ROWS:
        raise SystemExit(f"expected {ROWS} rows, found {len(df)}")

    # The file has no year. Its rows are in date order (May 2008 to November 2010), and the month
    # wraps from December to March: a new year starts at each step where the month number falls.
    month_num = df["month"].map(MONTHS)
    if month_num.isna().any():
        raise SystemExit("unknown month name")
    wraps = (month_num.diff() < 0).cumsum()
    df["year"] = (FIRST_YEAR + wraps).astype("int64")
    df["month_num"] = month_num.astype("int64")
    # Months since May 2008 (0 = May 2008).
    df["month_index"] = ((df["year"] - FIRST_YEAR) * 12 + df["month_num"] - 5).astype("int64")

    df = df.rename(columns={c: c.replace(".", "_") for c in df.columns})
    df = df.rename(columns={"y": "subscribed"})
    df["subscribed"] = (df["subscribed"] == "yes").astype("int64")

    df.to_parquet(out_path, index=False)
    print("rows", len(df), "duplicates", int(df.duplicated().sum()), "dtypes_str", str(df["job"].dtype))
    print("years", sorted(df["year"].unique().tolist()), "wrap pairs",
          sorted(set(zip(month_num.shift()[wraps.diff().fillna(0) > 0].astype(int),
                         month_num[wraps.diff().fillna(0) > 0].astype(int)))))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
