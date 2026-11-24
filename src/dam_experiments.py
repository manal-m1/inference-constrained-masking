# %% [markdown]
# # Dependency-Aware Attribute Masking: Experiment Pipeline
#
# This notebook runs all experiments of the paper *Dependency-Aware Attribute Masking for
# Tabular Data Release* for one dataset.
#
# | Component | Section |
# |---|---|
# | Masking operators and local differential privacy baseline | 4 |
# | Attribute-level policies: dual sensitivity score (DSS) and fuzzy controller | 5 |
# | Utility (train on release, test on real), group fairness, model-level membership inference | 6 |
# | Attacks on the release: direct and correlation-based attribute inference, record linkage | 7 |
# | Attribute-level search: NSGA-III and random search with equal budget | 8 |
# | Dependency-aware masking (DAM) and its attribute-level ablation (DAM-S) | 9 |
# | Experiment loop, aggregation, diagnostics, figures | 10-14 |
#
# **Data protocol.** The data are split into disjoint, stratified partitions:
# `release` (the table to be published; the records attacked), `val` (policy selection),
# `aux_opt` (adversary's auxiliary data during the search), `aux_eval` (adversary's auxiliary
# data for the final audit), and `test` (final utility and fairness). The test split is never used
# before a policy is frozen; the final privacy audit uses a freshly trained adversary (`aux_eval`)
# and a fresh random draw of the mask.

# %%
# !pip install -q pymoo   # uncomment on Colab / Kaggle

import os
# Avoid thread oversubscription (OpenMP in gradient boosting + joblib in random forests) on
# 2-vCPU machines such as Colab or Kaggle; without this the evaluation can be >10x slower.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, time, io, zipfile, urllib.request, warnings
from IPython.display import display
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              HistGradientBoostingClassifier, HistGradientBoostingRegressor)
from sklearn.metrics import (roc_auc_score, f1_score, balanced_accuracy_score, accuracy_score,
                             mean_absolute_error, mean_squared_error, normalized_mutual_info_score)

warnings.filterwarnings("ignore")
try:
    import pymoo  # noqa
    HAS_PYMOO = True
except ImportError:
    HAS_PYMOO = False
print("pymoo available:", HAS_PYMOO)

# %% [markdown]
# ## 1. Configuration
# `FAST=True` runs a small smoke test (a few minutes); `FAST=False` runs the configuration
# reported in the paper (five seeds).

# %%
FAST = True

CONFIG = dict(
    DATASET="adult",         # "adult" | "bank" | "compas" | "synthetic"
    DATA_PATH=None,           # local CSV with header; None = download from the public source
    N_ROWS=15000,             # stratified subsample size (Adult and Bank)
    DATA_SEED=0,              # seed of the subsample
    SEEDS=[0, 1, 2, 3, 4],    # seeds for splits, masking draws and models
    SPLIT=dict(release=0.45, val=0.15, aux_opt=0.10, aux_eval=0.10, test=0.20),
    RF_TREES=60,              # trees of the downstream classifier and of the audit attacker
    ATTACKERS=["rf", "hgb"],  # audit attackers; reported risk = maximum over attackers
    UNIFORM_GRID=[0.25, 0.5, 0.75, 1.0],
    EPS_GRID=[0.5, 1, 2, 4, 8],   # total per-record epsilon over the masked attributes
    N_RANDOM=3,               # random attribute-level policies
    N_LINK_TARGETS=500,       # targets of the record-linkage attack
    RUN_NSGA=True,
    RUN_2OBJ=False,           # additional search without the fairness objective
    POP=16, GEN=6,            # NSGA-III budget: 96 evaluations
    OPT_PRIVACY="direct",     # privacy objective of the search: "direct" | "both"
    THRESHOLD=0.5,
    MIN_GROUP=30,             # minimum group size for fairness metrics
    DROP_BANK_DURATION=True,  # 'duration' is only known after the call (target leakage)
    BANK_FILE="bank-additional-full.csv",   # Bank Marketing variant (41,188 records)
    OPT_RF_TREES=30,          # lighter models used inside the search loops
    RUN_DAM=True,             # dependency-aware masking (Section 9)
    DAM_TAUS=[0.25, 0.4],     # risk budgets tau (maximum lift per sensitive attribute)
    DAM_STEP=0.25,            # strength increment
    DAM_MARGIN=0.02,          # safety margin: the search targets tau - margin
    DAM_EO_TOL=0.05,          # tolerance on the validation equalized-odds gap w.r.t. the raw release
    DAM_K=3,                  # maximum number of carrier columns per sensitive attribute
    OUT_DIR="results",        # see below for Google Drive on Colab
)
# --- Colab: store results on Google Drive so that they survive disconnections ---
# from google.colab import drive; drive.mount("/content/drive")
# CONFIG["OUT_DIR"] = "/content/drive/MyDrive/dam_results"
if FAST:
    CONFIG.update(N_ROWS=4000, SEEDS=[0, 1], RF_TREES=30, ATTACKERS=["rf"], DAM_TAUS=[0.4],
                  UNIFORM_GRID=[0.5, 1.0], EPS_GRID=[1, 8], N_RANDOM=1,
                  N_LINK_TARGETS=200, POP=8, GEN=2)

DATASET_SPECS = {
    "adult": dict(target="class", protected="sex",
                  qis=["age", "race", "sex", "marital-status", "native-country", "occupation"]),
    "bank": dict(target="y", protected="marital",
                 qis=["age", "job", "marital", "education", "default", "housing"]),
    # On COMPAS the masked attributes (age, prior counts) are also the main predictors of the target.
    "compas": dict(target="two_year_recid", protected="race",
                   qis=["age", "sex", "race", "priors_count", "juv_fel_count", "c_charge_degree"]),
    "synthetic": dict(target="income", protected="sex",
                      qis=["age", "race", "sex", "marital", "country", "occupation"]),
}
SPEC = DATASET_SPECS[CONFIG["DATASET"]]
print(json.dumps(CONFIG, indent=1))

# %% [markdown]
# ## 2. Data
# Adult: OpenML (`adult`, version 2). Bank Marketing: UCI archive (`bank-additional-full.csv` by
# default; set `BANK_FILE="bank-full.csv"` for the other variant). COMPAS: ProPublica, with
# ProPublica's standard filtering. `synthetic`: a small Adult-like table for smoke tests.

# %%
def _clean(df):
    df = df.copy()
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip().replace({"?": "Unknown", "nan": "Unknown"})
    return df

def load_adult(path=None):
    if path:
        df = pd.read_csv(path)
    else:
        from sklearn.datasets import fetch_openml
        df = fetch_openml("adult", version=2, as_frame=True).frame
    df.columns = [c.strip() for c in df.columns]
    df = _clean(df)
    df["class"] = (df["class"].str.replace(".", "", regex=False) == ">50K").astype(int)
    return df

def _find_csv_in_zip(zbytes, name):
    z = zipfile.ZipFile(io.BytesIO(zbytes))
    for n in z.namelist():
        if n.endswith(name):
            return z.read(n)
    for n in z.namelist():
        if n.endswith(".zip"):
            hit = _find_csv_in_zip(z.read(n), name)
            if hit is not None:
                return hit
    return None

def load_bank(path=None):
    if path:
        df = pd.read_csv(path, sep=None, engine="python")
    else:
        url = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
        raw = urllib.request.urlopen(url).read()
        df = pd.read_csv(io.BytesIO(_find_csv_in_zip(raw, CONFIG.get("BANK_FILE", "bank-additional-full.csv"))), sep=";")
    df = _clean(df)
    df["y"] = (df["y"] == "yes").astype(int)
    if CONFIG["DROP_BANK_DURATION"] and "duration" in df:
        df = df.drop(columns="duration")
    return df

def load_compas(path=None):
    """ProPublica COMPAS two-year recidivism data with ProPublica's standard filtering."""
    url = "https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv"
    df = pd.read_csv(path or url)
    df = df[(df.days_b_screening_arrest.between(-30, 30)) & (df.is_recid != -1)
            & (df.c_charge_degree != "O") & (df.score_text != "N/A")]
    cols = ["sex", "age", "race", "juv_fel_count", "juv_misd_count", "juv_other_count",
            "priors_count", "c_charge_degree", "two_year_recid"]   # the COMPAS score is excluded
    return _clean(df[cols].reset_index(drop=True))

def make_synthetic(n=20000, seed=0):
    """Small synthetic table with dependencies between attributes (smoke tests only)."""
    r = np.random.default_rng(seed)
    sex = r.choice(["Male", "Female"], n, p=[0.67, 0.33])
    race = r.choice(["White", "Black", "Asian", "Other"], n, p=[0.85, 0.09, 0.04, 0.02])
    age = np.clip(r.normal(39, 13, n), 17, 90).round()
    married_p = 1 / (1 + np.exp(-(age - 30) / 6)) * np.where(sex == "Male", 0.75, 0.45)
    u = r.random(n)
    marital = np.where(u < married_p, "Married",
                       np.where(age < 30, "Never-married", r.choice(["Divorced", "Widowed", "Never-married"], n)))
    edu = np.clip(r.normal(10, 2.5, n), 1, 16).round()
    occ_hi = (edu > 11) & (r.random(n) < 0.7)
    occupation = np.where(occ_hi, r.choice(["Exec", "Prof"], n),
                          np.where(sex == "Male", r.choice(["Craft", "Transport", "Sales"], n),
                                   r.choice(["Clerical", "Service", "Sales"], n)))
    country = r.choice(["US", "Mexico", "Philippines", "Germany", "Other"], n, p=[0.9, 0.03, 0.02, 0.02, 0.03])
    hours = np.clip(r.normal(40, 12, n) + 4 * (sex == "Male"), 1, 99).round()
    logit = -7 + 0.04 * age + 0.35 * edu + 0.02 * hours + 0.9 * (marital == "Married") + 0.5 * occ_hi
    income = (r.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(dict(age=age, race=race, sex=sex, marital=marital, country=country,
                             occupation=occupation, education_num=edu, hours=hours, income=income))

loader = {"adult": load_adult, "bank": load_bank, "compas": load_compas,
          "synthetic": lambda p=None: make_synthetic(seed=CONFIG["DATA_SEED"])}[CONFIG["DATASET"]]
DF_FULL = loader(CONFIG["DATA_PATH"])
TARGET, PROT, QIS = SPEC["target"], SPEC["protected"], SPEC["qis"]
assert all(c in DF_FULL for c in QIS + [TARGET, PROT]), "unexpected column names"

if len(DF_FULL) > CONFIG["N_ROWS"]:
    DF, _ = train_test_split(DF_FULL, train_size=CONFIG["N_ROWS"], stratify=DF_FULL[TARGET],
                             random_state=CONFIG["DATA_SEED"])
else:
    DF = DF_FULL
DF = DF.reset_index(drop=True)
FEATS = [c for c in DF.columns if c != TARGET]
RELEASE_COLS = list(DF.columns)          # the released table also contains the target
print(DF.shape, "| positive rate:", round(DF[TARGET].mean(), 3))
print("Masked sensitive attributes:", QIS, "| protected attribute:", PROT)

# %% [markdown]
# ### 2.1 Attribute roles
# Every masked quasi-identifier is also treated as a sensitive attribute `S` (an inference target).
# The prediction target is released and never masked. The protected attribute used for fairness
# is part of the masked set; fairness is always computed with its original values.

# %%
def is_num(s):
    return pd.api.types.is_numeric_dtype(s)

def is_num_target(s):
    return is_num(s) and s.nunique() > 15

roles = pd.DataFrame({
    "attribute": DF.columns,
    "type": ["numerical" if is_num(DF[c]) else "categorical" for c in DF.columns],
    "masked / sensitive": [c in QIS for c in DF.columns],
    "target": [c == TARGET for c in DF.columns],
    "protected": [c == PROT for c in DF.columns],
    "distinct values": [DF[c].nunique() for c in DF.columns],
})
roles

# %% [markdown]
# ## 3. Disjoint splits

# %%
def make_splits(df, seed):
    fr = CONFIG["SPLIT"]
    y = df[TARGET].to_numpy()
    idx = np.arange(len(df))
    rest, test = train_test_split(idx, test_size=fr["test"], stratify=y, random_state=seed)
    out, remaining, rem_frac = {"test": test}, rest, 1 - fr["test"]
    names = ["release", "val", "aux_opt", "aux_eval"]
    for name in names[:-1]:
        share = fr[name] / rem_frac
        a, b = train_test_split(remaining, train_size=share, stratify=y[remaining], random_state=seed)
        out[name], remaining, rem_frac = a, b, rem_frac - fr[name]
    out["aux_eval"] = remaining
    # leakage check: the partitions are disjoint and cover the data
    allidx = np.concatenate(list(out.values()))
    assert len(allidx) == len(set(allidx)) == len(df), "splits are not disjoint"
    return {k: df.iloc[v].reset_index(drop=True) for k, v in out.items()}

# %% [markdown]
# ## 4. Masking operators (statistics fitted on `release` only)
# Five operators with strength `t` in [0, 1]. Microaggregation is not defined for categorical
# attributes and falls back to generalization.

# %%
MAXB, KMAX = 20, 50
OTHER, SUPP = "__OTHER__", "__SUPP__"

class AttrMasker:
    def __init__(self, s):
        self.num = is_num(s)
        if self.num:
            v = s.to_numpy(float)
            self.lo, self.hi = float(v.min()), float(v.max())
            self.range = max(self.hi - self.lo, 1e-9)
            self.std = float(v.std()) or 1.0
            self.med = float(np.median(v))
            self.edges, self.reps = {}, {}
            for nb in range(1, MAXB + 1):
                e = np.unique(np.quantile(v, np.linspace(0, 1, nb + 1)))
                if len(e) < 2:
                    e = np.array([self.lo, self.hi + 1e-9])
                b = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
                reps = np.array([np.median(v[b == k]) if np.any(b == k) else (e[k] + e[k + 1]) / 2
                                 for k in range(len(e) - 1)])
                self.edges[nb], self.reps[nb] = e, reps
        else:
            vc = s.value_counts()
            self.cats = vc.index.to_numpy()
            self.probs = (vc / vc.sum()).to_numpy()

    def apply(self, x, op, t, rng):
        if op == "none" or t <= 0:
            return x.copy()
        n = len(x)
        if self.num:
            v = x.to_numpy(float).copy()
            if op == "generalize":
                nb = max(1, int(round(MAXB * (1 - t))))
                e = self.edges[nb]
                b = np.clip(np.searchsorted(e, v, side="right") - 1, 0, len(e) - 2)
                v = self.reps[nb][b]
            elif op == "noise":
                v = np.clip(v + rng.laplace(0, t * self.std, n), self.lo, self.hi)
            elif op == "swap":
                k = int(round(t * n))
                i = rng.choice(n, k, replace=False)
                v[i] = v[rng.permutation(i)]
            elif op == "suppress":
                v[rng.random(n) < t] = self.med
            elif op == "microaggregate":
                k = max(2, int(round(1 + t * (KMAX - 1))))
                order = np.argsort(v, kind="stable")
                starts = np.arange(0, n, k)
                if len(starts) > 1 and n - starts[-1] < k:
                    starts = starts[:-1]
                sums = np.add.reduceat(v[order], starts)
                sizes = np.diff(np.append(starts, n))
                means = np.repeat(sums / sizes, sizes)
                v[order] = means
            else:
                raise ValueError(op)
            return pd.Series(v, index=x.index)
        v = x.astype(str).to_numpy().copy()
        if op in ("generalize", "microaggregate"):
            K = len(self.cats)
            m = int(round(K * (1 - t)))
            if K - m == 1:      # merging a single category is a renaming and gives no protection,
                m -= 1          # so at least two categories are merged (binary: all mapped to OTHER)
            v = np.where(np.isin(v, self.cats[:m]), v, OTHER)
        elif op == "noise":
            msk = rng.random(n) < t
            v[msk] = rng.choice(self.cats, msk.sum(), p=self.probs)
        elif op == "swap":
            k = int(round(t * n))
            i = rng.choice(n, k, replace=False)
            v[i] = v[rng.permutation(i)]
        elif op == "suppress":
            v[rng.random(n) < t] = SUPP
        else:
            raise ValueError(op)
        return pd.Series(v, index=x.index)

    # ---- local differential privacy (epsilon-LDP per attribute) ----
    def ldp(self, x, eps, rng):
        n = len(x)
        if self.num:
            # Laplace mechanism on a bounded value, sensitivity = hi - lo. The bounds are taken from
            # the training data; a strict guarantee requires public bounds (e.g. age in [17, 90]).
            # The final clipping is post-processing.
            v = np.clip(x.to_numpy(float), self.lo, self.hi)
            v = np.clip(v + rng.laplace(0, self.range / eps, n), self.lo, self.hi)
            return pd.Series(v, index=x.index)
        # k-ary randomized response over the category domain
        cats = list(self.cats)
        k = len(cats)
        if k < 2:
            return x.copy()
        pos = {c: i for i, c in enumerate(cats)}
        true = np.array([pos.get(c, -1) for c in x.astype(str)])
        unseen = true < 0
        true[unseen] = rng.integers(0, k, unseen.sum())  # out-of-domain values: uniform draw
        keep = rng.random(n) < np.exp(eps) / (np.exp(eps) + k - 1)
        r = rng.integers(0, k - 1, n)
        other = r + (r >= true)
        out = np.where(keep, true, other)
        return pd.Series(np.array(cats, dtype=object)[out], index=x.index)


def fit_maskers(release):
    return {q: AttrMasker(release[q]) for q in QIS}

def apply_policy(df, policy, maskers, rng):
    """policy = {attribute: (operator, strength)}; returns a masked copy."""
    out = df.copy()
    for q, (op, t) in policy.items():
        out[q] = maskers[q].apply(df[q], op, float(t), rng)
    return out

def apply_ldp(df, eps_total, maskers, rng):
    """Sequential composition: eps_i = eps_total / |masked attributes| per record.
    Guarantee: eps_total-LDP for the masked columns only. The other columns and the target are
    released unchanged and are not covered by any guarantee."""
    out = df.copy()
    e = eps_total / len(QIS)
    for q in QIS:
        out[q] = maskers[q].ldp(df[q], e, rng)
    return out

def info_loss(orig, masked, maskers):
    vals = []
    for q in QIS:
        m = maskers[q]
        if m.num:
            vals.append(np.mean(np.abs(orig[q].to_numpy(float) - masked[q].to_numpy(float))) / m.range)
        else:
            vals.append(np.mean(orig[q].astype(str).to_numpy() != masked[q].astype(str).to_numpy()))
    return float(np.mean(vals))

# %% [markdown]
# ## 5. Attribute-level policies: dual sensitivity score and fuzzy controller
# `p_i` is the mean normalized mutual information (NMI) between attribute `i` and every other
# attribute (numerical attributes discretized into 10 quantile bins), and `u_i` its NMI with the
# target; both are scaled to [0, 1] by their maximum over the masked attributes, and
# `DSS_i = p_i (1 - u_i)`. A Mamdani controller maps (`p_i`, `u_i`) to an operator and an initial
# strength. The `DSS-only` policy uses the controller's operator with strength equal to the
# normalized DSS.

# %%
def _disc(s):
    if is_num(s) and s.nunique() > 10:
        return pd.qcut(s.rank(method="first"), 10, labels=False).astype(str)
    return s.astype(str)

def dss_scores(release):
    disc = {c: _disc(release[c]) for c in release.columns}
    p, u = {}, {}
    for q in QIS:
        others = [c for c in release.columns if c not in (q, TARGET)]
        p[q] = np.mean([normalized_mutual_info_score(disc[q], disc[o]) for o in others])
        u[q] = normalized_mutual_info_score(disc[q], disc[TARGET])
    pm, um = max(p.values()) or 1, max(u.values()) or 1
    p = {q: p[q] / pm for q in QIS}
    u = {q: u[q] / um for q in QIS}
    dss = {q: p[q] * (1 - u[q]) for q in QIS}
    return p, u, dss

def _mu(x):
    return {"low": max(0.0, 1 - x / 0.5), "medium": max(0.0, 1 - abs(x - 0.5) / 0.5),
            "high": max(0.0, (x - 0.5) / 0.5)}

LEVEL = {"none": 0.0, "light": 0.25, "medium": 0.5, "strong": 0.8}
RULES = {("low", "low"): ("none", "none"), ("low", "medium"): ("noise", "light"),
         ("low", "high"): ("none", "none"),
         ("medium", "low"): ("generalize", "medium"), ("medium", "medium"): ("microaggregate", "medium"),
         ("medium", "high"): ("microaggregate", "light"),
         ("high", "low"): ("suppress", "strong"), ("high", "medium"): ("generalize", "strong"),
         ("high", "high"): ("microaggregate", "medium")}

def fuzzy_policy(p, u):
    pol = {}
    for q in QIS:
        mr, mu = _mu(p[q]), _mu(u[q])
        fired = [(mr[a] * mu[b], RULES[(a, b)]) for a, b in RULES if mr[a] * mu[b] > 0]
        wsum = sum(w for w, _ in fired)
        t0 = sum(w * LEVEL[lv] for w, (_, lv) in fired) / wsum if wsum else 0.0
        op = max(fired, key=lambda z: z[0])[1][0] if fired else "none"
        pol[q] = (op, t0 if op != "none" else 0.0)
    return pol

def search_ops(fpol, maskers):
    """Operator per attribute used by the searches: the controller's operator, with 'none'
    replaced by a default (noise for numerical, generalization for categorical attributes)."""
    return {q: (op if op != "none" else ("noise" if maskers[q].num else "generalize"))
            for q, (op, _) in fpol.items()}

# %% [markdown]
# ## 6. Utility, fairness, and model-level membership inference
# * **Utility**: a classifier is trained on the released table and evaluated on the original test
#   records (train on release, test on real). `AUC_maskedtest` reports the AUC on a test set masked
#   with the same mechanism, for comparison.
# * **Equalized-odds gap** computed with the **original** protected attribute of the test records;
#   groups smaller than `MIN_GROUP` are excluded; NaN if fewer than two valid groups remain.
# * **Membership inference** attacks the downstream model (members: released records;
#   non-members: masked test records). It measures model leakage, not the privacy of the table,
#   and is reported as a secondary metric.

# %%
def encode_fit(train_df, cols):
    cat = [c for c in cols if not is_num(train_df[c])]
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                         encoded_missing_value=-2)
    if cat:
        enc.fit(train_df[cat].astype(str))
    return cols, cat, enc

def encode(df, spec):
    cols, cat, enc = spec
    X = df[cols].copy()
    if cat:
        X[cat] = enc.transform(df[cat].astype(str))
    return X.to_numpy(float)

def fairness(y, yhat, g):
    tpr, fpr, pr = {}, {}, {}
    for grp in np.unique(g):
        m = g == grp
        if m.sum() < CONFIG["MIN_GROUP"] or (y[m] == 1).sum() < 5 or (y[m] == 0).sum() < 5:
            continue
        tpr[grp] = yhat[m & (y == 1)].mean()
        fpr[grp] = yhat[m & (y == 0)].mean()
        pr[grp] = yhat[m].mean()
    if len(tpr) < 2:
        return dict(EO=np.nan, TPR_gap=np.nan, FPR_gap=np.nan, DPD=np.nan, n_groups=len(tpr))
    tg = max(tpr.values()) - min(tpr.values())
    fg = max(fpr.values()) - min(fpr.values())
    return dict(EO=max(tg, fg), TPR_gap=tg, FPR_gap=fg,
                DPD=max(pr.values()) - min(pr.values()), n_groups=len(tpr))

def utility_fairness(release, eval_real, eval_masked, seed, mia=True, n_trees=None):
    spec = encode_fit(release, FEATS)
    clf = RandomForestClassifier(n_estimators=n_trees or CONFIG["RF_TREES"], random_state=seed, n_jobs=-1)
    clf.fit(encode(release, spec), release[TARGET])
    y = eval_real[TARGET].to_numpy()
    pr = clf.predict_proba(encode(eval_real, spec))[:, 1]
    yhat = (pr >= CONFIG["THRESHOLD"]).astype(int)
    out = dict(AUC=roc_auc_score(y, pr), F1=f1_score(y, yhat), BACC=balanced_accuracy_score(y, yhat))
    out.update(fairness(y, yhat, eval_real[PROT].astype(str).to_numpy()))   # original attribute
    if eval_masked is not None:
        out["AUC_maskedtest"] = roc_auc_score(y, clf.predict_proba(encode(eval_masked, spec))[:, 1])
    if mia and eval_masked is not None:
        rng = np.random.default_rng(seed)
        n = min(len(release), len(eval_masked))
        mem = release.iloc[rng.choice(len(release), n, replace=False)]
        def conf(d):
            p = clf.predict_proba(encode(d, spec))
            return p[np.arange(len(d)), d[TARGET].to_numpy()]
        s = np.r_[conf(mem), conf(eval_masked.iloc[:n])]
        lab = np.r_[np.ones(n), np.zeros(n)]
        out["MIA_model_adv"] = 2 * abs(roc_auc_score(lab, s) - 0.5)
    return out

# %% [markdown]
# ## 7. Attacks on the released table
# **Attribute inference.** The masking mechanism is public (Kerckhoffs's principle). The adversary
# holds original auxiliary records (`aux_*`), applies the same mechanism to them (independent random
# draw) to obtain pairs (released view, original S), trains a model, and applies it to the released
# records.
# * **Direct view**: inputs are all released columns, including the masked S'.
# * **Correlation view**: inputs are all released columns except S'.
#
# *Lift*: categorical `(BACC - 1/K) / (1 - 1/K)`; numerical `1 - RMSE / RMSE_baseline`
# (baseline: auxiliary mean). 0 means the adversary learns nothing, 1 means exact recovery.
#
# **Record linkage.** The adversary knows the **original** quasi-identifiers of a target and searches
# the released table for the closest record (numerical: |difference| / range; categorical: 0/1,
# and 0.5 against an uninformative `__OTHER__` / `__SUPP__` value). Success = 1/|ties| if the true
# record is among the closest ones. Random baseline = 1/n.

# %%
def make_attacker(kind, numeric, seed):
    if kind == "rf":
        return (RandomForestRegressor if numeric else RandomForestClassifier)(
            n_estimators=CONFIG["RF_TREES"], random_state=seed, n_jobs=-1)
    if kind == "hgb":
        # early stopping keeps multi-class targets with many categories tractable
        return (HistGradientBoostingRegressor if numeric else HistGradientBoostingClassifier)(
            max_iter=100, early_stopping=True, validation_fraction=0.15, n_iter_no_change=5,
            random_state=seed)
    if kind == "rf_opt":   # lighter attacker used inside the search loops only
        return (RandomForestRegressor if numeric else RandomForestClassifier)(
            n_estimators=CONFIG["OPT_RF_TREES"], random_state=seed, n_jobs=-1)
    raise ValueError(kind)

def attack_one(rel_masked, rel_orig, aux_masked, aux_orig, S, scenario, kind, seed):
    cols = [c for c in RELEASE_COLS if not (scenario == "corr" and c == S)]
    spec = encode_fit(aux_masked, cols)
    numeric = is_num_target(rel_orig[S])
    ytr = aux_orig[S].to_numpy(float) if numeric else aux_orig[S].astype(str).to_numpy()
    yte = rel_orig[S].to_numpy(float) if numeric else rel_orig[S].astype(str).to_numpy()
    if not numeric:
        # very rare classes in the auxiliary data are grouped for training
        # (stratified early stopping requires at least two examples per class)
        vals, cnt = np.unique(ytr, return_counts=True)
        rare = vals[cnt < 5]
        ytr = np.where(np.isin(ytr, rare), "__RARE__", ytr)
    Xtr = encode(aux_masked, spec)
    if not numeric and 0 < (ytr == "__RARE__").sum() < 5:   # the rare group itself is too small
        keep = ytr != "__RARE__"
        Xtr, ytr = Xtr[keep], ytr[keep]
    m = make_attacker(kind, numeric, seed)
    m.fit(Xtr, ytr)
    pred = m.predict(encode(rel_masked, spec))
    if numeric:
        rmse = mean_squared_error(yte, pred) ** 0.5
        base = mean_squared_error(yte, np.full_like(yte, ytr.mean())) ** 0.5
        return dict(MAE=mean_absolute_error(yte, pred), RMSE=rmse, RMSE_base=base,
                    lift=1 - rmse / base if base > 0 else np.nan)
    K = len(np.unique(yte))
    bacc = balanced_accuracy_score(yte, pred)
    vals, cnt = np.unique(ytr[ytr != "__RARE__"], return_counts=True)
    return dict(BACC=bacc, macroF1=f1_score(yte, pred, average="macro"),
                ACC=accuracy_score(yte, pred), ACC_majority=np.mean(yte == vals[cnt.argmax()]),
                K=K, lift=(bacc - 1 / K) / (1 - 1 / K) if K > 1 else np.nan)

def attribute_inference(rel_masked, rel_orig, aux_masked, aux_orig, seed, scenarios=("direct", "corr"),
                        attackers=None):
    attackers = attackers or CONFIG["ATTACKERS"]
    rows = []
    for S, sc, kind in product(QIS, scenarios, attackers):
        r = attack_one(rel_masked, rel_orig, aux_masked, aux_orig, S, sc, kind, seed)
        rows.append(dict(attr=S, scenario=sc, attacker=kind, **r))
    return pd.DataFrame(rows)

def linkage(rel_masked, rel_orig, maskers, seed):
    rng = np.random.default_rng(seed)
    n = len(rel_masked)
    idx = rng.choice(n, min(CONFIG["N_LINK_TARGETS"], n), replace=False)
    D = np.zeros((len(idx), n))
    for q in QIS:
        if maskers[q].num:
            r = rel_masked[q].to_numpy(float)
            t = rel_orig[q].to_numpy(float)[idx]
            D += np.abs(t[:, None] - r[None, :]) / maskers[q].range
        else:
            r = rel_masked[q].astype(str).to_numpy()
            t = rel_orig[q].astype(str).to_numpy()[idx]
            uninf = np.isin(r, [OTHER, SUPP])
            D += np.where(uninf[None, :], 0.5, (t[:, None] != r[None, :]).astype(float))
    d_true = D[np.arange(len(idx)), idx]
    dmin = D.min(1)
    ties = (D <= dmin[:, None] + 1e-9).sum(1)
    top1 = np.where(d_true <= dmin + 1e-9, 1 / ties, 0.0)
    rank = (D < d_true[:, None] - 1e-9).sum(1)
    return dict(link_top1=float(top1.mean()), link_top10=float(np.mean(rank < 10)),
                link_random=1 / n, link_unique_share=float(np.mean((ties == 1) & (top1 == 1))))

# %% [markdown]
# ## 8. Attribute-level search: NSGA-III (fuzzy warm start) and random search, equal budget
# Objectives are computed **only** on `val` (utility, equalized-odds gap) and on the release attacked
# with `aux_opt` (privacy): minimize (1 - AUC, direct inference lift, EO gap). The final policy is
# selected by normalized ideal-point distance (L2) on the non-dominated set.

# %%
def opt_objectives(tvec, ops, sp, maskers, seed, k, use_fair=True):
    pol = {q: (ops[q], float(t)) for q, t in zip(QIS, tvec)}
    rng = np.random.default_rng(10_000 * seed + k)
    rel_m = apply_policy(sp["release"], pol, maskers, rng)
    aux_m = apply_policy(sp["aux_opt"], pol, maskers, rng)
    uf = utility_fairness(rel_m, sp["val"], None, seed, mia=False)
    sc = ("direct",) if CONFIG["OPT_PRIVACY"] == "direct" else ("direct", "corr")
    att = attribute_inference(rel_m, sp["release"], aux_m, sp["aux_opt"], seed, scenarios=sc, attackers=["rf_opt"])
    L = att.groupby("attr")["lift"].max().mean()
    eo = uf["EO"] if np.isfinite(uf["EO"]) else 1.0
    return [1 - uf["AUC"], L, eo] if use_fair else [1 - uf["AUC"], L]

def nondominated(F):
    F = np.asarray(F)
    keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if keep[i]:
            dom = np.all(F <= F[i], 1) & np.any(F < F[i], 1)
            if dom.any():
                keep[i] = False
    return keep

def select_ideal(X, F):
    nd = nondominated(F)
    Xn, Fn = X[nd], F[nd]
    lo, hi = Fn.min(0), Fn.max(0)
    Z = (Fn - lo) / np.where(hi - lo > 0, hi - lo, 1)
    return Xn[np.argmin(np.linalg.norm(Z, axis=1))]

def hypervolume(F, ref):
    from pymoo.indicators.hv import HV
    return float(HV(ref_point=ref)(F[nondominated(F)]))

def run_search(sp, ops, fpol, maskers, seed, use_fair=True):
    n_obj = 3 if use_fair else 2
    budget = CONFIG["POP"] * CONFIG["GEN"]
    from pymoo.core.problem import ElementwiseProblem
    from pymoo.algorithms.moo.nsga3 import NSGA3
    from pymoo.util.ref_dirs import get_reference_directions
    from pymoo.optimize import minimize
    log = {"X": [], "F": []}
    counter = [0]

    class P(ElementwiseProblem):
        def __init__(self):
            super().__init__(n_var=len(QIS), n_obj=n_obj, xl=0.0, xu=1.0)
        def _evaluate(self, x, out, *a, **kw):
            counter[0] += 1
            f = opt_objectives(x, ops, sp, maskers, seed, counter[0], use_fair)
            log["X"].append(x.copy()); log["F"].append(f)
            out["F"] = f

    rng = np.random.default_rng(seed)
    t0 = np.array([fpol[q][1] for q in QIS])
    X0 = rng.random((CONFIG["POP"], len(QIS)))
    nf = max(1, CONFIG["POP"] // 4)
    X0[:nf] = np.clip(t0 + rng.normal(0, 0.05, (nf, len(QIS))), 0, 1)   # fuzzy warm start
    ref = get_reference_directions("das-dennis", n_obj, n_partitions=4 if n_obj == 3 else 12)
    algo = NSGA3(ref_dirs=ref, pop_size=CONFIG["POP"], sampling=X0)
    minimize(P(), algo, ("n_gen", CONFIG["GEN"]), seed=seed, verbose=False)
    Xg, Fg = np.array(log["X"])[:budget], np.array(log["F"])[:budget]

    # random search: same budget, same objectives, same selection rule
    Xr = np.random.default_rng(seed + 999).random((budget, len(QIS)))
    Fr = np.array([opt_objectives(x, ops, sp, maskers, seed, 50_000 + i, use_fair) for i, x in enumerate(Xr)])

    allF = np.vstack([Fg, Fr])
    lo, hi = allF.min(0), allF.max(0)
    nz = lambda F: (F - lo) / np.where(hi - lo > 0, hi - lo, 1)
    refp = np.full(n_obj, 1.1)
    return dict(x_nsga=select_ideal(Xg, Fg), x_rs=select_ideal(Xr, Fr),
                HV_nsga=hypervolume(nz(Fg), refp), HV_rs=hypervolume(nz(Fr), refp),
                n_evals=len(Xg) + len(Xr))


# %% [markdown]
# ## 9. Dependency-aware masking (DAM)
# **Problem.** For every sensitive attribute S, enforce `max(R_dir(S), R_cor(S)) <= tau` at minimum
# utility loss, where **any column except the target** may be masked, subject to a tolerance on the
# equalized-odds gap.
#
# **Algorithm.**
# 1. *Carrier discovery*: for each S, an attacker is trained on part of `release` to predict S
#    without S; permutation importance on the held-out part of `release` identifies the columns that
#    carry information about S (at most `DAM_K`, covering 80% of the importance; the target is
#    excluded because it cannot be masked).
# 2. *Greedy masking*: while some S violates `tau - margin` (risk measured with `aux_opt`), take the
#    S with the largest violation and try to raise by one step the strength of S or of one of its
#    carriers (if no step helps: the maximum strength, then suppression of the column); apply the
#    action with the largest ratio (risk reduction) / (AUC loss on `val`), subject to
#    EO(val) <= EO_raw(val) + tolerance.
# 3. *Infeasibility*: if no admissible action reduces the risk of S, S is reported as infeasible.
#
# **DAM-S** (ablation): same rules, but only the column S itself may be masked.

# %%
from sklearn.inspection import permutation_importance

def find_carriers(release, seed, k_max=None, share=0.8):
    k_max = k_max or CONFIG["DAM_K"]
    a_, b_ = train_test_split(release, test_size=0.3, random_state=seed)
    car, rows = {}, []
    def _imp(target, cols, numeric, scoring):
        spec = encode_fit(a_, cols)
        conv = (lambda d: d[target].to_numpy(float)) if numeric else (lambda d: d[target].astype(str).to_numpy())
        m = make_attacker("rf_opt", numeric, seed).fit(encode(a_, spec), conv(a_))
        pi = permutation_importance(m, encode(b_, spec), conv(b_), scoring=scoring,
                                    n_repeats=3, random_state=seed, n_jobs=1)
        return np.clip(pi.importances_mean, 0, None)
    for S in QIS:
        cols = [c for c in RELEASE_COLS if c != S]
        num = is_num_target(release[S])
        imp = _imp(S, cols, num, "neg_root_mean_squared_error" if num else "balanced_accuracy")
        order, tot, cum, chosen = np.argsort(-imp), imp.sum(), 0.0, []
        for i in order:
            if cols[i] == TARGET or imp[i] <= 0:
                continue
            chosen.append(cols[i]); cum += imp[i]
            if len(chosen) >= k_max or (tot > 0 and cum / tot >= share):
                break
        car[S] = chosen
        rows += [dict(seed=seed, target=S, attr=cols[i], importance=float(imp[i]),
                      share=float(imp[i] / tot) if tot > 0 else 0.0) for i in order]
    imp_y = _imp(TARGET, FEATS, False, "roc_auc")
    toty = imp_y.sum()
    rows += [dict(seed=seed, target=TARGET, attr=c, importance=float(v),
                  share=float(v / toty) if toty > 0 else 0.0) for c, v in zip(FEATS, imp_y)]
    return car, rows

def _risk_S(rel_m, aux_m, sp, S, seed):
    return max(attack_one(rel_m, sp["release"], aux_m, sp["aux_opt"], S, sc, "rf_opt", seed)["lift"]
               for sc in ("direct", "corr"))

def dam_search(sp, maskers_all, ops, carriers, seed, tau, use_carriers=True):
    t0 = time.time()
    target = tau - CONFIG["DAM_MARGIN"]
    step = CONFIG["DAM_STEP"]
    op_of = {a: (ops[a] if a in ops else ("noise" if maskers_all[a].num else "generalize")) for a in FEATS}
    strength = {a: 0.0 for a in FEATS}
    policy = lambda: {a: (op_of[a], v) for a, v in strength.items() if v > 0}
    def masked(pol, k):
        rng = np.random.default_rng(1_000_003 * seed + k)
        return (apply_policy(sp["release"], pol, maskers_all, rng),
                apply_policy(sp["aux_opt"], pol, maskers_all, rng))
    k, evals = 0, 1
    rel_m, aux_m = masked(policy(), k)
    uf = utility_fairness(rel_m, sp["val"], None, seed, mia=False, n_trees=CONFIG["OPT_RF_TREES"])
    gamma = uf["EO"] + CONFIG["DAM_EO_TOL"] if np.isfinite(uf["EO"]) else np.inf
    risk = {S: _risk_S(rel_m, aux_m, sp, S, seed) for S in QIS}
    risk0 = dict(risk)
    infeasible, log = set(), []
    blocked_eo = 0
    while True:
        viol = {S: risk[S] - target for S in QIS if risk[S] > target and S not in infeasible}
        if not viol:
            break
        S = max(viol, key=viol.get)
        cands = [S] + (carriers[S] if use_carriers else [])
        k += 1
        best = None
        # pass 1: one step on the current operator; pass 2 (if no step helps): maximum strength,
        # then complete suppression of the column as a last resort
        for jump in ("step", "max"):
            actions = []
            for a in cands:
                if strength[a] >= 1 and op_of[a] == "suppress":
                    continue
                if jump == "step" and strength[a] < 1:
                    actions.append((a, op_of[a], min(1.0, strength[a] + step)))
                elif jump == "max":
                    if strength[a] + step < 1:
                        actions.append((a, op_of[a], 1.0))
                    if op_of[a] != "suppress":
                        actions.append((a, "suppress", 1.0))
            for a, op_new, new_t in actions:
                old_t, old_op = strength[a], op_of[a]
                strength[a], op_of[a] = new_t, op_new
                rm, am = masked(policy(), k)
                r = _risk_S(rm, am, sp, S, seed)
                u = utility_fairness(rm, sp["val"], None, seed, mia=False, n_trees=CONFIG["OPT_RF_TREES"])
                evals += 1
                strength[a], op_of[a] = old_t, old_op
                eo_ok = (not np.isfinite(u["EO"])) or u["EO"] <= gamma
                gain = risk[S] - r
                if gain > 0.005 and not eo_ok:
                    blocked_eo += 1
                if gain <= 0.005 or not eo_ok:
                    continue
                score = gain / (max(uf["AUC"] - u["AUC"], 0.0) + 0.002)
                if best is None or score > best[0]:
                    best = (score, a, r, u, new_t, op_new)
            if best is not None:
                break
        if best is None:
            infeasible.add(S)
            log.append(dict(step=k, S=S, action="infeasible", risk=risk[S], blocked_eo=blocked_eo))
            continue
        _, a, r, u, new_t, op_new = best
        strength[a], op_of[a] = new_t, op_new
        uf = u
        rel_m, aux_m = masked(policy(), k)
        for S2 in QIS:   # masking cannot raise other risks: only violated attributes are re-evaluated
            if S2 not in infeasible and risk[S2] > target:
                risk[S2] = _risk_S(rel_m, aux_m, sp, S2, seed)
        log.append(dict(step=k, S=S, action=a, t=strength[a], risk=risk[S], auc=u["AUC"], eo=u["EO"]))
    return dict(policy={a: [op, float(v)] for a, (op, v) in policy().items()},
                infeasible=sorted(infeasible), iters=k, evals=evals, risk0=risk0, risk=risk,
                auc_val=uf["AUC"], eo_val=uf["EO"], gamma=gamma, blocked_eo=blocked_eo, log=log, sec=round(time.time() - t0, 1))

# %% [markdown]
# ## 10. Experiment loop
# Every method is evaluated on the same splits with the same protocol. Parametric baselines are
# evaluated over a grid of parameters. The final evaluation of each frozen policy uses a fresh
# masking draw, attackers trained on `aux_eval`, and utility and fairness on `test`.

# %%
def final_eval(name, param, seed, sp, maskers, masker_fn, policy_desc=""):
    rng = np.random.default_rng(777_000 + seed)
    rel_m = masker_fn(sp["release"], rng)
    aux_m = masker_fn(sp["aux_eval"], rng)
    test_m = masker_fn(sp["test"], rng)
    t = time.time()
    uf = utility_fairness(rel_m, sp["test"], test_m, seed)
    att = attribute_inference(rel_m, sp["release"], aux_m, sp["aux_eval"], seed)
    lk = linkage(rel_m, sp["release"], maskers, seed)
    robust = att.groupby(["attr", "scenario"])["lift"].max().unstack()   # maximum over attackers
    row = dict(dataset=CONFIG["DATASET"], method=name, param=param, seed=seed,
               L_direct=robust["direct"].mean(), L_corr=robust["corr"].mean(),
               IL=info_loss(sp["release"], rel_m, maskers), policy=policy_desc,
               eval_sec=round(time.time() - t, 1), **uf, **lk)
    att.insert(0, "seed", seed); att.insert(0, "param", param); att.insert(0, "method", name)
    return row, att

def pol_str(pol):
    return "; ".join(f"{q}:{op}@{t:.2f}" for q, (op, t) in pol.items())

# %% [markdown]
# ### 10.1 Incremental saving and resumption
# Every evaluation is **written to disk as soon as it finishes**. If the session stops, run the
# notebook again: everything already in `results/` is skipped. On Colab, point `OUT_DIR` to Google
# Drive (configuration cell) so that the files survive a disconnection. `SEEDS_TO_RUN` can also be
# used to run one seed per session.

# %%
BASE = f"{CONFIG['OUT_DIR']}/{CONFIG['DATASET']}"
os.makedirs(BASE, exist_ok=True)
F_RES, F_ATT = f"{BASE}/results_by_seed.csv", f"{BASE}/attacks_by_attribute.csv"
F_DSS, F_SEARCH = f"{BASE}/dss_fuzzy.csv", f"{BASE}/search_hv.csv"
json.dump(CONFIG, open(f"{BASE}/config.json", "w"), indent=1)

def _append(df, path):
    df.to_csv(path, mode="a", header=not os.path.exists(path), index=False)

def _done_keys():
    if not os.path.exists(F_RES):
        return set()
    d = pd.read_csv(F_RES, dtype={"param": str})
    return set(zip(d["method"], d["param"].astype(str), d["seed"]))

def _search_cache(seed, tag):
    path = f"{BASE}/search_seed{seed}_{tag}.json"
    return path, (json.load(open(path)) if os.path.exists(path) else None)

def seed_context(seed):
    sp = make_splits(DF, seed)
    maskers = fit_maskers(sp["release"])              # fitted on the release split only
    p, u, dss = dss_scores(sp["release"])            # idem
    fpol = fuzzy_policy(p, u)
    return sp, maskers, p, u, dss, fpol, search_ops(fpol, maskers)

# %% [markdown]
# ### 10.2 Runtime estimate
# Times one final evaluation and one search evaluation on the first seed and extrapolates.
# Set `ESTIMATE_FIRST=False` to skip this step.

# %%
ESTIMATE_FIRST = True
SEEDS_TO_RUN = CONFIG["SEEDS"]          # e.g. [0], then [1], ... to run one seed per session

if ESTIMATE_FIRST:
    sp, maskers, p, u, dss, fpol, ops = seed_context(SEEDS_TO_RUN[0])
    pol = {q: (ops[q], 0.5) for q in QIS}
    t = time.time(); final_eval("_bench", "-", 0, sp, maskers, lambda d, r: apply_policy(d, pol, maskers, r))
    t_final = time.time() - t
    t = time.time(); opt_objectives(np.full(len(QIS), 0.5), ops, sp, maskers, 0, 1)
    t_opt = time.time() - t
    n_final = 1 + len(CONFIG["UNIFORM_GRID"]) + CONFIG["N_RANDOM"] + 2 + len(CONFIG["EPS_GRID"])
    n_opt = 0
    if CONFIG["RUN_NSGA"] and HAS_PYMOO:
        nv = 2 if CONFIG["RUN_2OBJ"] else 1
        n_final += 2 * nv
        n_opt = 2 * CONFIG["POP"] * CONFIG["GEN"] * nv
    per_seed = n_final * t_final + n_opt * t_opt
    done = _done_keys()
    print(f"one final evaluation ~ {t_final:.1f}s | one search evaluation ~ {t_opt:.1f}s")
    print(f"per seed ~ {per_seed/60:.0f} min ({n_final} final evaluations + {n_opt} search evaluations), "
          f"excluding DAM")
    print(f"for {len(SEEDS_TO_RUN)} seed(s) ~ {len(SEEDS_TO_RUN)*per_seed/60:.0f} min "
          f"(already saved: {len(done)} rows)")

# %% [markdown]
# ### 10.3 Run (resumable)

# %%
T0 = time.time()
for seed in SEEDS_TO_RUN:
    ts = time.time()
    sp, maskers, p, u, dss, fpol, ops = seed_context(seed)
    done = _done_keys()
    if not os.path.exists(F_DSS) or seed not in set(pd.read_csv(F_DSS)["seed"]):
        _append(pd.DataFrame([dict(seed=seed, attr=q, p=p[q], u=u[q], DSS=dss[q], fuzzy_op=fpol[q][0],
                                   fuzzy_t=fpol[q][1]) for q in QIS]), F_DSS)

    def run(name, param, fn, desc=""):
        if (name, str(param), seed) in done:
            return
        t = time.time()
        r, a = final_eval(name, param, seed, sp, maskers, fn, desc)
        _append(pd.DataFrame([r]), F_RES); _append(a, F_ATT)
        print(f"  seed {seed} | {name} {param}: {time.time() - t:.0f}s")

    run("Raw", "-", lambda d, r: d.copy())
    for t in CONFIG["UNIFORM_GRID"]:
        pol = {q: (ops[q], t) for q in QIS}
        run("Uniform", f"t={t}", lambda d, r, pol=pol: apply_policy(d, pol, maskers, r), pol_str(pol))
    rr = np.random.default_rng(seed + 123)
    for i in range(CONFIG["N_RANDOM"]):
        pol = {q: (ops[q], float(rr.random())) for q in QIS}
        run("Random", f"#{i}", lambda d, r, pol=pol: apply_policy(d, pol, maskers, r), pol_str(pol))
    dmax = max(dss.values()) or 1
    pol = {q: (ops[q], dss[q] / dmax) for q in QIS}
    run("DSS-only", "-", lambda d, r, pol=pol: apply_policy(d, pol, maskers, r), pol_str(pol))
    run("Fuzzy-only", "-", lambda d, r: apply_policy(d, fpol, maskers, r), pol_str(fpol))
    for e in CONFIG["EPS_GRID"]:
        run("Local-DP", f"eps={e}", lambda d, r, e=e: apply_ldp(d, e, maskers, r))

    if CONFIG["RUN_NSGA"] and HAS_PYMOO:
        variants = [("3obj", True)] + ([("2obj", False)] if CONFIG["RUN_2OBJ"] else [])
        for tag, fair in variants:
            path, cache = _search_cache(seed, tag)
            if cache is None:
                t = time.time()
                s = run_search(sp, ops, fpol, maskers, seed, use_fair=fair)
                cache = dict(seed=seed, variant=tag, HV_nsga=s["HV_nsga"], HV_rs=s["HV_rs"],
                             n_evals=s["n_evals"], x_nsga=list(map(float, s["x_nsga"])),
                             x_rs=list(map(float, s["x_rs"])), sec=round(time.time() - t))
                json.dump(cache, open(path, "w"))
                _append(pd.DataFrame([{k: cache[k] for k in ("seed", "variant", "HV_nsga", "HV_rs", "n_evals", "sec")}]), F_SEARCH)
                print(f"  seed {seed} | search {tag}: {cache['sec']}s")
            for nm, x in [(f"NSGA-III-{tag}", cache["x_nsga"]), (f"RandomSearch-{tag}", cache["x_rs"])]:
                pol = {q: (ops[q], float(t)) for q, t in zip(QIS, x)}
                run(nm, "selected", lambda d, r, pol=pol: apply_policy(d, pol, maskers, r), pol_str(pol))
    if CONFIG["RUN_DAM"]:
        maskers_all = {a: AttrMasker(sp["release"][a]) for a in FEATS}   # fitted on the release split
        cpath = f"{BASE}/dam_carriers_seed{seed}.json"
        if os.path.exists(cpath):
            car = json.load(open(cpath))
        else:
            car, crow = find_carriers(sp["release"], seed)
            _append(pd.DataFrame(crow), f"{BASE}/dam_importances.csv")
            json.dump(car, open(cpath, "w"))
        for tau in CONFIG["DAM_TAUS"]:
            for variant, use_c in [("DAM", True), ("DAM-S", False)]:
                path = f"{BASE}/dam_seed{seed}_{variant}_tau{tau}.json"
                if os.path.exists(path):
                    res = json.load(open(path))
                else:
                    res = dam_search(sp, maskers_all, ops, car, seed, tau, use_carriers=use_c)
                    json.dump(res, open(path, "w"), default=float)
                    _append(pd.DataFrame([dict(seed=seed, variant=variant, tau=tau, iters=res["iters"],
                                               evals=res["evals"], n_masked=len(res["policy"]),
                                               masked=";".join(sorted(res["policy"])),
                                               infeasible=";".join(res["infeasible"]), sec=res["sec"])]),
                            f"{BASE}/dam_runs.csv")
                    print(f"  seed {seed} | {variant} tau={tau}: {res['sec']}s, infeasible={res['infeasible']}")
                pol = {a: (op, v) for a, (op, v) in res["policy"].items()}
                run(variant, f"tau={tau}", lambda d, r, pol=pol: apply_policy(d, pol, maskers_all, r), pol_str(pol))
    print(f"seed {seed} finished in {time.time() - ts:.0f}s")
print(f"Total: {time.time() - T0:.0f}s")

RES = pd.read_csv(F_RES, dtype={"param": str})
ATTR = pd.read_csv(F_ATT, dtype={"param": str})
print("Seeds available:", sorted(RES["seed"].unique()), "| rows:", len(RES))

# %% [markdown]
# ## 11. Aggregated results (mean and 95% confidence interval over seeds)
# With fewer than six seeds a two-sided exact Wilcoxon test cannot reach p < 0.05, so only effect
# sizes and confidence intervals are reported. Directions: AUC higher is better; L_direct, L_corr,
# link_*, EO and MIA lower is better.

# %%
METRICS = ["AUC", "AUC_maskedtest", "F1", "L_direct", "L_corr", "link_top1", "link_top10",
           "EO", "TPR_gap", "FPR_gap", "DPD", "MIA_model_adv", "IL"]

def ci95(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))

g = RES.groupby(["method", "param"], sort=False)
SUMMARY = g[METRICS].mean().round(3)
CI = g[METRICS].agg(ci95).round(3)
SUMMARY.insert(0, "n_seeds", g.size())
SUMMARY.to_csv(f"{BASE}/summary_mean.csv"); CI.to_csv(f"{BASE}/summary_ci95.csv")
pd.set_option("display.width", 220)
print("Means"); display(SUMMARY)
print("95% CI half-width"); display(CI)

# %%
def paired_diff(ref=("Uniform", "t=0.5"), metrics=("AUC", "L_direct", "L_corr", "link_top1", "EO")):
    out = []
    refdf = RES[(RES.method == ref[0]) & (RES.param == ref[1])].set_index("seed")
    if refdf.empty:
        return pd.DataFrame()
    for (m, pa), d in RES.groupby(["method", "param"], sort=False):
        d = d.set_index("seed")
        common = d.index.intersection(refdf.index)
        for met in metrics:
            diff = (d.loc[common, met] - refdf.loc[common, met]).to_numpy(float)
            r = dict(method=m, param=pa, metric=met, mean_diff=np.nanmean(diff), ci95=ci95(diff), n=len(diff))
            if len(diff) >= 6 and np.any(diff != 0):
                r["wilcoxon_p"] = stats.wilcoxon(diff).pvalue
            out.append(r)
    return pd.DataFrame(out).round(4)

PAIRED = paired_diff()
PAIRED.to_csv(f"{BASE}/paired_vs_uniform05.csv", index=False)
PAIRED.pivot_table(index=["method", "param"], columns="metric", values="mean_diff", sort=False)

# %% [markdown]
# ## 12. Diagnostics

# %% [markdown]
# ### 12.1 Direct versus correlation view, per attribute
# When `L_corr` is close to `L_direct` for a masked attribute, masking that attribute alone does not
# protect it: it can be reconstructed from the other released columns (the inference floor).

# %%
rob = (ATTR.groupby(["method", "param", "seed", "attr", "scenario"])["lift"].max()
       .groupby(["method", "param", "attr", "scenario"]).mean().unstack("scenario").round(3))
rob["gap_direct_minus_corr"] = (rob["direct"] - rob["corr"]).round(3)
rob

# %% [markdown]
# ### 12.2 Does the DSS predict the empirical risk?
# Spearman correlation, over the masked attributes, between `p_i` and the correlation-view lift on
# the raw release (the number of attributes is small, so this is indicative only).

# %%
DSSDF = pd.read_csv(F_DSS)
raw_corr = (ATTR[(ATTR.method == "Raw") & (ATTR.scenario == "corr")]
            .groupby(["seed", "attr"])["lift"].max().reset_index())
mm = DSSDF.merge(raw_corr, on=["seed", "attr"])
rhos = [stats.spearmanr(d["p"], d["lift"]).statistic for _, d in mm.groupby("seed")]
print("Spearman(p_i, empirical correlation-view risk) per seed:", np.round(rhos, 2))
DSSDF.groupby("attr")[["p", "u", "DSS", "fuzzy_t"]].mean().round(3).join(
    mm.groupby("attr")["lift"].mean().rename("raw_corr_lift").round(3))

# %% [markdown]
# ### 12.3 NSGA-III versus random search (equal budget, normalized hypervolume on `val`)

# %%
SEARCHDF = pd.read_csv(F_SEARCH) if os.path.exists(F_SEARCH) else pd.DataFrame()
if len(SEARCHDF):
    print(SEARCHDF.groupby("variant")[["HV_nsga", "HV_rs"]].agg(["mean", ci95]).round(3))
    print("Seeds where NSGA-III > random search:",
          int((SEARCHDF.HV_nsga > SEARCHDF.HV_rs).sum()), "/", len(SEARCHDF))
else:
    print("Search not run (RUN_NSGA=False or pymoo missing).")

# %% [markdown]
# ## 13. Trade-off figures
# Parametric baselines are drawn as curves; selected policies as points. Error bars: 95% confidence
# intervals over seeds (standard deviation with fewer than three seeds).

# %%
ERR = CI if RES["seed"].nunique() >= 3 else g[METRICS].std().round(3)
ERR_LABEL = "95% CI" if RES["seed"].nunique() >= 3 else "std"

def tradeoff(ax, ycol, ylabel):
    for m in RES["method"].unique():
        mu = SUMMARY.loc[m]; ci = ERR.loc[m]
        x, y = mu["AUC"].to_numpy(), mu[ycol].to_numpy()
        style = "-o" if len(x) > 1 else "s"
        ax.errorbar(x, y, xerr=ci["AUC"].to_numpy(), yerr=ci[ycol].to_numpy(), fmt=style,
                    capsize=2, label=m, ms=5, lw=1)
        if m in ("Local-DP", "Uniform"):
            for xi, yi, pa in zip(x, y, mu.index):
                ax.annotate(pa, (xi, yi), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("Utility: AUC, train on release / test on real (higher is better)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=.3)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
tradeoff(axes[0], "L_direct", "Direct inference lift (lower is more private)")
tradeoff(axes[1], "L_corr", "Correlation-view inference lift (lower is better)")
tradeoff(axes[2], "link_top1", "Record linkage, top-1 success (lower is better)")
axes[2].axhline(RES["link_random"].mean(), ls="--", c="grey", lw=1)
axes[0].legend(fontsize=8)
fig.suptitle(f"{CONFIG['DATASET']}: privacy-utility trade-off ({RES['seed'].nunique()} seeds, bars = {ERR_LABEL})")
plt.tight_layout(); plt.savefig(f"{BASE}/tradeoff.pdf"); plt.savefig(f"{BASE}/tradeoff.png", dpi=150)
plt.show()

# %%
fig, ax = plt.subplots(figsize=(12, 4))
lab = [f"{m}\n{p}" for m, p in SUMMARY.index]
ax.bar(range(len(lab)), SUMMARY["EO"], yerr=ERR["EO"], capsize=2, color="#5b8def")
ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, fontsize=7, rotation=60)
ax.set_ylabel("Equalized-odds gap, original protected attribute (lower is better)")
ax.grid(axis="y", alpha=.3); plt.tight_layout()
plt.savefig(f"{BASE}/fairness.pdf"); plt.savefig(f"{BASE}/fairness.png", dpi=150); plt.show()

# %% [markdown]
# ## 14. Output files
# Written to `results/<dataset>/`: per-seed results, per-attribute attack results, means and
# confidence intervals, paired differences, DSS and fuzzy decisions, search hypervolumes, DAM policies,
# carrier importances and run logs, trade-off and fairness figures, and the configuration.
