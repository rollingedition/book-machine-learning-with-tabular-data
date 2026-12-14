# Data card: calls.parquet

## Source

- **Dataset:** Bank Marketing, the version with social and economic context (`bank-additional-full.csv`), from the UCI Machine Learning Repository, dataset 222.
- **DOI:** 10.24432/C5K306 (https://doi.org/10.24432/C5K306). UCI's page says it was donated on 13 February 2012.
- **Archive:** https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
  - SHA-256 of the archive: `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4`
  - SHA-256 of `bank-additional/bank-additional-full.csv` inside its inner archive: `74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8`
- **Rows:** 41,188 calls, from May 2008 to November 2010. The file holds 20 inputs and the label.

## Licence

The UCI dataset page says:

> This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license. This allows for the sharing and adaptation of the datasets for any purpose, provided that the appropriate credit is given.

The archive's notes file (`bank-additional-names.txt`) says:

> This dataset is publicly available for research. The details are described in [Moro et al., 2014]. Please include this citation if you plan to use this database:

The notes' sentence is a citation request. The book distributes this table under UCI's CC BY 4.0 statement, with the citation below. Nothing else from the archive ships: its macOS metadata, its `.Rhistory` file, the other UCI files and the 10% sample are left out.

## Citation

Moro, S., Cortez, P., and Rita, P. (2014). A Data-Driven Approach to Predict the Success of Bank Telemarketing. *Decision Support Systems*. doi:10.1016/j.dss.2014.03.001

The notes file says the five economic columns come from Banco de Portugal's published national indicators.

## What the book changed

`data/prepare.py` reads the CSV from the archive, checks both SHA-256 values, and writes `calls.parquet`. The changes are:

- Dotted column names are written with underscores (`emp_var_rate`, `cons_price_idx`, `cons_conf_idx`, `nr_employed`).
- The label `y` is written as `subscribed`, 1 for "yes" and 0 for "no".
- `year`, `month_num` and `month_index` are added (see below).
- Nothing is dropped. The 12 exact duplicate rows are kept, and `unknown` and `999` are left as the file has them.

## Reconstructed month

The file has no year column. Its rows are in date order, from May 2008 to November 2010 (the notes say so). The month name wraps from December to March once per year. `year` starts at 2008 and goes up by one at each row where the month number falls. This happens once, at December 2008 to March 2009, and once more at December 2009 to March 2010.

- `month_num` is 1 to 12. `month_index` is months since May 2008, so 0 is May 2008.
- 26 months have rows. September 2008 and every January and February are absent from the file.
- Check: the four monthly and quarterly economic columns (`emp_var_rate`, `cons_price_idx`, `cons_conf_idx`, `nr_employed`) take exactly one combination in each of the 26 months, and 26 combinations in all. The daily `euribor3m` is not part of this check.

The year is a reconstruction. The file itself does not state it.

## Columns and when each is known

Timing is taken from the notes file's attribute descriptions. The notes do not give the time each record was entered.

| Column | Type | Known | Notes |
| --- | --- | --- | --- |
| `age` | number | before the call | client record |
| `job` | category (12 levels) | before the call | `unknown` in 330 rows |
| `marital` | category (4) | before the call | `unknown` in 80 rows |
| `education` | category (8) | before the call | `unknown` in 1,731 rows |
| `default` | category (3) | before the call | has credit in default; `unknown` in 8,597 rows |
| `housing` | category (3) | before the call | has housing loan; `unknown` in 990 rows |
| `loan` | category (3) | before the call | has personal loan; `unknown` in 990 rows |
| `contact` | category (2) | when the call is placed | `cellular` or `telephone` |
| `month` | category (`jan` to `dec`) | when the call is placed | last contact month, as the file has it |
| `day_of_week` | category (`mon` to `fri`) | when the call is placed | last contact day |
| `duration` | number, seconds | after the call | the notes say it is not known before a call, and it strongly predicts the label |
| `campaign` | number | after the call | contacts in this campaign for this client, including the last contact |
| `pdays` | number | before the call | days since last contact in a previous campaign; 999 means never contacted (96.3% of rows) |
| `previous` | number | before the call | contacts before this campaign |
| `poutcome` | category (`failure`, `nonexistent`, `success`) | before the call | outcome of the previous campaign |
| `emp_var_rate` | number | at the call | employment variation rate, quarterly |
| `cons_price_idx` | number | at the call | consumer price index, monthly |
| `cons_conf_idx` | number | at the call | consumer confidence index, monthly |
| `euribor3m` | number | at the call | three-month Euribor rate, daily |
| `nr_employed` | number | at the call | number of employees, quarterly |
| `year`, `month_num`, `month_index` | integer | reconstructed | see Reconstructed month; the file has no year |
| `subscribed` | 0 or 1 | after the call | the label |

The notes say some attributes were left out "due to privacy concerns". The table holds age, job, marital status, education, and whether a client has a loan or a credit default. It holds no names, IDs or contact details.

## Missing and sentinel values

- `unknown` is a label in six categorical columns: `job`, `marital`, `education`, `default`, `housing` and `loan`. It is kept as text.
- `pdays = 999` means the client was never contacted before. It is not a number of days.

## Rebuilding the file

```
python -I data/prepare.py bank-marketing.zip data/calls.parquet
```

The script takes the archive from its path. It stops if the archive or the CSV differs from the SHA-256 values above.
