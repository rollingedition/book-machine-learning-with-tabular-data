# Data card: calls.parquet

## Source

- **Dataset:** UCI Machine Learning Repository, Bank Marketing, the version with social and economic context
  (`bank-additional-full.csv`; UCI id 222; DOI 10.24432/C5K306). 41,188 calls from May 2008 to November 2010, 20
  inputs and the label.
- **Citation:** Moro, S., Cortez, P. and Rita, P. (2014). "A Data-Driven Approach to Predict the Success of Bank
  Telemarketing". *Decision Support Systems*. doi:10.1016/j.dss.2014.03.001. The five economic columns come from
  the central bank of the country where the calls were made, as the dataset's notes say.
- **Licence:** the source page gives this statement: "This dataset is licensed under a Creative Commons Attribution
  4.0 International (CC BY 4.0) license. This allows for the sharing and adaptation of the datasets for any purpose,
  provided that the appropriate credit is given." The dataset's notes file (2014) gives this one: "This dataset is
  publicly available for research". The licence stated by the source governs. The CC BY 4.0 legal code is at
  <https://creativecommons.org/licenses/by/4.0/legalcode>.

## Files

| File | What it is |
| --- | --- |
| `calls.parquet` | All 41,188 calls, 25 columns. Parquet key-value metadata holds the source, the licence, the preparation script's version and the SHA-256 of the archive and of the CSV. |
| `prepare.py` | Reads the CSV from the source archive, checks both SHA-256 values, and writes `calls.parquet`. Its output bytes are the same on every run. |

`prepare.py` reads only `bank-additional-full.csv` from the archive. The archive's other files are never written.

## Columns and when each is known

"Known" means known when the team picks the client to call, before the call is placed, for a prediction next month.

| Column | Type | Known | Role |
| --- | --- | --- | --- |
| `age` | int | before the call (client attribute) | feature |
| `job` | category, 12 levels including `unknown` | before the call | feature |
| `marital` | category, 4 levels including `unknown` | before the call | feature |
| `education` | category, 8 levels including `unknown` | before the call | feature |
| `default` | category: `no`, `yes`, `unknown` | before the call (credit default on record) | feature |
| `housing` | category: `no`, `yes`, `unknown` | before the call (housing loan on record) | feature |
| `loan` | category: `no`, `yes`, `unknown` | before the call (personal loan on record) | feature |
| `contact` | category: `cellular`, `telephone` | before the call (the channel used) | feature |
| `month` | category: `mar` to `dec` (the calendar month of the call, as the file has it) | at the call | feature |
| `day_of_week` | category: `mon` to `fri` | at the call | feature |
| `campaign` | int, contacts in this campaign including this call | at the call (the source counts this call) | feature |
| `pdays` | int, days since last contact in an earlier campaign; `999` means never contacted | before the call | feature (`999` is a sentinel, not a count) |
| `previous` | int, contacts before this campaign | before the call | feature |
| `poutcome` | category: `failure`, `nonexistent`, `success` | before the call | feature |
| `emp_var_rate` | float, quarterly employment variation rate | for the call's quarter | feature |
| `cons_price_idx` | float, monthly consumer price index | for the call's month | feature |
| `cons_conf_idx` | float, monthly consumer confidence index | for the call's month | feature |
| `euribor3m` | float, daily three-month rate | on the call's day | feature |
| `nr_employed` | float, quarterly number of employees | for the call's quarter | feature |
| `duration` | int, length of the call in seconds | only after the call ends | excluded (leak) |
| `subscribed` | int, 1 = yes, 0 = no | after the call (the outcome) | target |
| `call_month` | string `YYYY-MM`, reconstructed (below) | at the call (calendar period) | split key; never a feature |
| `planted_followup_code` | category: `docs_sent`, `callback_booked`, `no_followup` | after the call | excluded (planted leak) |
| `planted_account_opened_30d` | int, 1 = yes, 0 = no | within 30 days after the call | excluded (planted leak) |
| `planted_export_batch` | category: `batch_a`, `batch_b` | at export, after the outcomes | excluded (planted leak) |

The economic columns carry the value for the call's period. The file has no publication dates, so the book assumes
the team had those values at the call and asks the reader to check that assumption for their own data.

The source's column names contain dots. `prepare.py` writes them with underscores (`emp_var_rate`, `cons_price_idx`,
`cons_conf_idx`, `nr_employed`). The source's `y` column is written as `subscribed`, 1 for "yes" and 0 for "no".

The six categorical columns `job`, `marital`, `education`, `default`, `housing` and `loan` use `unknown` as a level.
It is kept as the file has it.

## Reconstructed month

The file has no year. Its rows are in date order, from May 2008 to November 2010, and the calendar month wraps from
December to March. `call_month` starts at 2008 and the year goes up by one at each row whose month number is lower
than the row before. That happens at December 2008 to March 2009, and again at December 2009 to March 2010.

- The file has calls in 26 months. September 2008 and the months of January and February are absent.
- **Check:** the four economic columns (`emp_var_rate`, `cons_price_idx`, `cons_conf_idx`, `nr_employed`) take one
  combination of values in each reconstructed month, and different months take different combinations. The
  preparation script stops if either part fails.

The year is a reconstruction. The source does not state it.

## Planted columns

The three `planted_` columns are synthetic. They are not in the source. They exist so the book can show what a leak
looks like and how each validation scheme handles one. Every example that uses them labels them as planted.

They are generated once, from the label and the reconstructed month, with `numpy.random.default_rng(20261213)`. The
four uniform draws `u1`, `u2`, `u3`, `u4` are each one array over all 41,188 rows in file order, drawn in that order.

- `planted_followup_code`: if `subscribed` is 1 and `u1 < 0.85`, or `subscribed` is 0 and `u1 < 0.02`, then
  `docs_sent`. Otherwise `callback_booked` when `u2 < 0.3`, else `no_followup`.
- `planted_account_opened_30d`: 1 when `u3 < 0.90` for a subscriber, 1 when `u3 < 0.03` for a non-subscriber, else 0.
- `planted_export_batch`: `batch_a` for a development call with `u4 < 0.97` and for a later call with `u4 >= 0.97`;
  `batch_b` otherwise. It tells development calls from later ones 97% of the time.

Development calls are those with `call_month` from 2008-05 to 2009-06. Later calls are those from 2009-07 to 2010-11.

## Known counts

- Rows: 41,188. Development calls: 36,939. Later calls: 4,249.
- Subscribed: 0.113 of all rows.
- Exact duplicate rows, counting the source's 20 inputs and the label: 12. They are kept.
- `pdays` equals 999 in 96% of rows.
- `unknown` appears in `default`, `education`, `job`, `marital`, `housing` and `loan`.

## Rebuilding the file

```
python -I examples/data/prepare.py ARCHIVE.zip examples/data/calls.parquet
```

`ARCHIVE.zip` is the source archive with the SHA-256 value that `prepare.py` pins. The script stops if the archive
or the CSV differs from those values.
