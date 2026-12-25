# Beyond Attribute-Level Privacy: Closing Inference Leaks in Structured Data

Reproducibility package for the paper *Beyond Attribute-Level Privacy: Closing Inference Leaks in Structured
Data* (Manal Gasmi, Karim Baïna, Salah Baïna), under submission to PVLDB Vol. 20.

## What the paper is about

Tables shared by organizations contain personally identifiable information (PII), sensitive personal
information (SPI) and sensitive PII (SPII). Current protection tools treat each attribute on its own:
a column labeled sensitive is masked, and the other columns are published unchanged. The paper shows that
a sensitive attribute often remains inferable from these other columns, so its protection is bounded by an
*inference floor* that masking the column itself cannot lower. It proposes **ICM** (Inference-Constrained Masking),
which finds the columns that carry information about each sensitive attribute, extends protection to them
under a fairness tolerance, and reports the attributes whose risk budget cannot be met.

This repository contains everything needed to check the results:

- the full experimental pipeline: attribute-level masking baselines, local differential privacy,
  NSGA-III and random search over per-attribute strengths, and ICM;
- the raw results behind every table and figure of the paper;
- the scripts that rebuild the tables and figures from these results.

## Repository layout

```
src/icm_experiments.py            experiment pipeline (jupytext "percent" source of the notebook)
notebooks/icm_experiments.ipynb   the same pipeline as a notebook (runs on Colab or Kaggle)
scripts/run_experiments.py        runs the pipeline for one dataset; resumable
analysis/                         scripts that rebuild the paper's tables and figures from results/
results/<dataset>/                raw outputs of the runs reported in the paper (CSV and JSON)
figures/                          figures produced by the scripts in analysis/
data/README.md                    data sources (the data are downloaded, not redistributed)
```

## Installation

Python 3.11 or later is required; the runs reported in the paper used Python 3.13.

```bash
pip install -r requirements.txt
```

## Reproducing the paper

### Option 1: rebuild the tables and figures from the included results (a few seconds)

```bash
python analysis/make_floor_figure.py           # Figure 1 (inference floors) and the numbers of the motivation study
python analysis/make_tables_and_tradeoff.py    # ICM tables (held-out results, carriers, cost) and the trade-off figure
python analysis/icm_analysis.py adult          # detailed report for one dataset (also: bank, compas)
```

The outputs are written to `figures/`: `floor.pdf`, `tradeoff_icm.pdf` and `latex_tables.json`.

### Option 2: rerun the experiments (a few hours)

```bash
python scripts/run_experiments.py --dataset adult
python scripts/run_experiments.py --dataset bank
python scripts/run_experiments.py --dataset compas
```

For each of five seeds, a run evaluates:

- the unprotected table;
- uniform masking at four strengths;
- random policies;
- policies built from the dual sensitivity score only, and from the fuzzy controller only;
- local DP at five privacy budgets;
- NSGA-III and random search, with 96 evaluations each;
- ICM and its attribute-level ablation ICM-S, at two risk budgets.

Results are saved to `results/<dataset>/` after every evaluation, so an interrupted run resumes where it
stopped. To start again from scratch, first move the existing `results/<dataset>/` folder elsewhere.

A quick check on a small synthetic table takes about three minutes:

```bash
python scripts/run_experiments.py --dataset synthetic --fast --no-estimate
```

Run times measured on a 2-vCPU machine:

| Dataset | Baselines | ICM |
|---|---|---|
| COMPAS | about 12 min | 10 to 30 min |
| Adult | about 18 min | 10 to 30 min |
| Bank Marketing | about 22 min | 10 to 30 min |

> **On 2-vCPU machines (Colab, Kaggle).** The pipeline sets `OMP_NUM_THREADS=1`. Without this setting,
> the OpenMP threads of gradient boosting and the joblib threads of random forests compete for the two
> cores, and a run can become more than ten times slower. For the same reason, do not run two datasets
> in parallel on two cores.

## Where each result comes from

| Element of the paper | File(s) |
|---|---|
| Motivation study: held-out results table | `results/*/summary_mean.csv`, `results/*/summary_ci95.csv` |
| Inference floor figure | `analysis/make_floor_figure.py`, `results/*/attacks_by_attribute.csv` |
| ICM held-out results and satisfaction rates | `analysis/make_tables_and_tradeoff.py` |
| Carrier analysis table | `results/*/icm_importances.csv` |
| ICM cost and infeasibility table | `results/*/icm_runs.csv` |
| Trace of one ICM run (Adult, seed 0) | `results/adult/icm_seed0_ICM_tau0.25.json` (field `log`) |
| NSGA-III vs. random search hypervolume | `results/*/search_hv.csv` |
| Experiment configuration | `results/*/config.json` |

Content of the main result files:

- `results_by_seed.csv`: one row per method, parameter and seed, with utility (AUC when training on the
  protected table and testing on real data, and AUC on a protected test set), attack lifts, record-linkage
  success, fairness gaps and information loss.
- `attacks_by_attribute.csv`: one row per method, parameter, seed, attribute, attack view and attacker.
- `icm_seed<s>_<variant>_tau<t>.json`: the frozen ICM policy, the attributes reported infeasible, the
  oracle risks and the log of every iteration.

## Protocol in brief

- **Splits.** Each dataset is split into disjoint stratified parts: release (45%), validation (15%),
  two auxiliary sets for the adversary (10% each, one used during the search and one kept for the final
  audit) and test (20%).
- **No leakage.** Masking statistics, the dual sensitivity score and carrier discovery use the release
  split only. Policies are selected on the validation split.
- **Final audit.** The selected policy is applied with a fresh random draw. Attackers (the stronger of a
  random forest and a gradient-boosted ensemble) are trained on the auxiliary split not used during the
  search, and utility and fairness are measured on the test split.
- **Seeds.** 0 to 4.

**About the privacy guarantees.** The privacy results are **empirical**: they measure the success of a
stated class of attackers. They are not differential privacy guarantees. The local DP baseline satisfies
epsilon-local differential privacy for the perturbed columns only.
## Platform demonstration

The methods of this line of work are deployed in **DataShield**, a data and AI governance platform running on
the Hortonworks Data Platform (HDFS, Hive, HBase, Atlas, Ranger). The demonstration guide shows the platform
screen by screen on synthetic data, explains every number displayed, and maps each feature to the
contribution it implements:

- [docs/demo/DataShield_Demo_Guide.pdf](docs/demo/DataShield_Demo_Guide.pdf) (LaTeX source and figures in `docs/demo/`)

The guide is supplementary material: it is not needed to reproduce the results of the paper.
## License

Code: MIT (see `LICENSE`). Data: see `data/README.md` for sources and terms of use.
