# Data

No data file is redistributed in this repository. The experiment script downloads each
dataset from its public source when `--data-path` is not given.

| Dataset | Source used by the code | Rows used | Notes |
|---|---|---|---|
| Adult | OpenML `adult`, version 2 (same 48,842 records as the UCI Adult data) | 15,000 (stratified subsample, `DATA_SEED=0`) | target `class` (>50K) |
| Bank Marketing | UCI archive 222, file `bank-additional-full.csv` (41,188 records) | 15,000 (stratified subsample) | `duration` dropped (known only after the call) |
| COMPAS | ProPublica `compas-analysis`, `compas-scores-two-years.csv` | 6,172 after ProPublica's standard filtering | COMPAS score excluded from features |

URLs:
- https://www.openml.org/d/1590
- https://archive.ics.uci.edu/static/public/222/bank+marketing.zip
- https://github.com/propublica/compas-analysis

To run offline, place the CSV files in this folder and pass `--data-path`, e.g.
`python scripts/run_experiments.py --dataset compas --data-path data/compas-scores-two-years.csv`.
A local Adult CSV must have a header row with the OpenML column names.

Please check the terms of use of each source before redistributing the data.
