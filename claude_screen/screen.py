"""screen.py: three-way diabetes screening with Random Forest and XGBoost.

Run:  python screen.py MLNN_assignment_data_2026A.xlsx      (everything goes to ./results)

A clinic sorts patients into three zones by predicted risk: RULE OUT (no test),
GREY (a clinician reviews) and REFER (straight to testing).
"""
NPV_TARGET = 0.93          # share truly healthy among those ruled out
PPV_TARGET = 0.70          # share truly diabetic among those referred
SPLITS = {"81/19": 0.19, "63/37": 0.37}        # name: test share
SEEDS = range(10)
TRAIN_SIZES = [200, 300, 400, 500, 614]        # learning curve on one fixed 20 % test set

import os
import re
import sys
import time
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import openpyxl
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss
import xgboost as xgb

warnings.filterwarnings("ignore")

OUT = "results"
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
            "insulin", "bmi", "pedigree", "age"]
OUTCOME = "outcome"
ZERO_IMPOSSIBLE = {"glucose", "blood_pressure", "skin_thickness", "insulin", "bmi"}
AGE_EDGES = [0, 30, 40, 50, 60, np.inf]
AGE_LABELS = ["<30", "30-39", "40-49", "50-59", "60+"]
FOREST, XGBOOST = "Random Forest", "XGBoost"
MODELS = [FOREST, XGBOOST]
FOLDS = 5
N_TREES = 200
MAX_ROUNDS = 1500
N_JOBS = -1
HEALTHY_C, DIABETIC_C = "#2b7bba", "#d7301f"
ZONES = ["rule out", "grey", "refer"]

# Each grid is ordered from the simplest model to the most complex one, so the
# one-standard-error rule can take the first value that is good enough.
FOREST_START = {"max_depth": None, "min_samples_leaf": 1, "max_features": 3}
FOREST_GRID = {
    "max_depth": [2, 3, 4, 5, 6, 8, 12, None],          # shallower = simpler
    "min_samples_leaf": [40, 20, 10, 5, 2, 1],          # bigger leaves = simpler
    "max_features": [1, 2, 3, 5, 8],                    # fewer candidates = more averaging
}
XGB_START = {"max_depth": 3, "min_child_weight": 1, "learning_rate": 0.1,
             "subsample": 1.0, "n_rounds": 100}
XGB_GRID = {
    "max_depth": [1, 2, 3, 4, 6],                       # shallower = simpler
    "min_child_weight": [16, 8, 4, 2, 1],               # heavier leaves = simpler
    "learning_rate": [0.3, 0.2, 0.1, 0.05, 0.02],       # larger step = fewer trees
    "subsample": [0.5, 0.7, 0.85, 1.0],                 # smaller sample = more regularised
}

MISSING_WORDS = {"?", "n/a", "na", "#n/a", "null", "none", "missing", "-999", "-999.0", "nan"}
TRUE_WORDS = {"true", "yes", "pos", "positive"}
FALSE_WORDS = {"false", "no", "neg", "negative"}
UNIT_RE = re.compile(r"(mg\s*/\s*dl|mm\s*hg|kg\s*/\s*m\s*(?:2|²|\^\s*2))", re.I)
QUOTES = "\"'“”‘’„`´"


# --------------------------------------------------------------------------- helpers

def _filled(v):
    return v is not None and not (isinstance(v, str) and v.strip() == "")


def _role(header):
    """Map a sheet header to one of the canonical column names (or None)."""
    h = re.sub(r"[^a-z]", "", str(header).lower())
    rules = [("pregnancies", ("preg",)), ("glucose", ("gluc",)),
             ("blood_pressure", ("bloodpressure", "pressure", "bp")),
             ("skin_thickness", ("skin",)), ("insulin", ("insulin",)),
             ("pedigree", ("pedigree", "dpf", "function")),
             ("bmi", ("bmi", "massindex", "bodymass")), ("age", ("age",)),
             ("outcome", ("outcome", "diabet", "class", "target", "label"))]
    for role, keys in rules:
        if any(k in h for k in keys):
            return role
    return None


def _typed_key(v):
    if not _filled(v):
        return "blank"
    if isinstance(v, bool):
        return f"b:{v}"
    if isinstance(v, (int, float, np.integer, np.floating)):
        return f"n:{float(v)!r}"
    return f"s:{v}"


def _logloss(y, p):
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _is_forest(name):
    return "forest" in name.lower()


def _age_band(x, age_fill):
    return pd.cut(x["age"].fillna(age_fill), AGE_EDGES, labels=AGE_LABELS,
                  right=False).astype(str)


def _make_forest(settings, seed):
    return RandomForestClassifier(
        n_estimators=N_TREES, max_depth=settings["max_depth"],
        min_samples_leaf=settings["min_samples_leaf"],
        max_features=settings["max_features"], random_state=seed, n_jobs=1)


def _make_xgb(settings, seed):
    return xgb.XGBClassifier(
        n_estimators=int(settings["n_rounds"]), max_depth=settings["max_depth"],
        min_child_weight=settings["min_child_weight"],
        learning_rate=settings["learning_rate"], subsample=settings["subsample"],
        objective="binary:logistic", eval_metric="logloss", tree_method="hist",
        random_state=seed, n_jobs=1)


class Fitted:
    """A trained model that knows how to prepare new patients for itself."""

    def __init__(self, model_name, settings, x_tr, y_tr, seed):
        self.name, self.x_tr = model_name, x_tr
        y_tr = np.asarray(y_tr)
        if _is_forest(model_name):
            xf, _ = fill_by_age_band(x_tr, x_tr.iloc[:1])
            self.model = _make_forest(settings, seed).fit(xf.values, y_tr)
        else:
            self.model = _make_xgb(settings, seed).fit(x_tr.values, y_tr)

    def risk(self, x):
        if _is_forest(self.name):
            _, x = fill_by_age_band(self.x_tr, x)
        return self.model.predict_proba(x.values)[:, 1]


def _fit_predict(model_name, settings, x_tr, y_tr, x_te, seed):
    return Fitted(model_name, settings, x_tr, y_tr, seed).risk(x_te)


def _forest_fold_loss(settings, x, y, tr, va, seed):
    risk = _fit_predict(FOREST, settings, x.iloc[tr], y[tr], x.iloc[va], seed)
    return _logloss(y[va], risk)


def _xgb_cv(settings, xv, y, folds, seed):
    params = {"objective": "binary:logistic", "eval_metric": "logloss",
              "tree_method": "hist", "max_depth": settings["max_depth"],
              "min_child_weight": settings["min_child_weight"],
              "eta": settings["learning_rate"], "subsample": settings["subsample"],
              "nthread": 1, "seed": seed}
    dtrain = xgb.DMatrix(xv, label=y, missing=np.nan)
    res = xgb.cv(params, dtrain, num_boost_round=MAX_ROUNDS, folds=folds,
                 early_stopping_rounds=50, seed=seed, verbose_eval=False)
    mean = float(res["test-logloss-mean"].iloc[-1])
    sd = float(res["test-logloss-std"].iloc[-1])          # population sd over folds
    return mean, sd / np.sqrt(len(folds) - 1), len(res)  # = sample sd / sqrt(k)


def _one_se(mean, se):
    best = int(np.argmin(mean))
    limit = mean[best] + se[best]
    return next(i for i in range(len(mean)) if mean[i] <= limit), best


def _zones(risk, low, high):
    risk = np.asarray(risk)
    out = np.full(len(risk), "grey", dtype=object)
    ruled_out = risk <= low
    out[(risk >= high) & ~ruled_out] = "refer"
    out[ruled_out] = "rule out"
    return out


def _oof(model_name, settings, x, y, seed):
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed + 1000).split(x, y))
    parts = Parallel(n_jobs=N_JOBS)(
        delayed(_fit_predict)(model_name, settings, x.iloc[tr], y[tr], x.iloc[va], seed)
        for tr, va in folds)
    oof = np.empty(len(y))
    for (_, va), p in zip(folds, parts):
        oof[va] = p
    return oof


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)


def _fmt(v):
    return "None" if v is None else f"{v:g}" if isinstance(v, float) else str(v)


# --------------------------------------------------------------------------- data

def load_cells(path):
    """The sheet exactly as typed: one blank row, header on row 2, 776 patients. No library may
    turn 'N/A', 'None' or 'null' into a blank before the changes are counted."""
    wb = openpyxl.load_workbook(path, data_only=True)       # openpyxl keeps text as text
    ws = wb.worksheets[0]
    rows = [list(r) for r in ws.iter_rows(min_row=1, values_only=True)]
    wb.close()
    start = next(i for i, r in enumerate(rows) if any(_filled(v) for v in r))
    header = [str(v).strip() if _filled(v) else f"column_{j + 1}"
              for j, v in enumerate(rows[start])]
    body, sheet_rows = [], []
    for i, r in enumerate(rows[start + 1:], start=start + 2):   # Excel row numbers
        if any(_filled(v) for v in r):
            r = (list(r) + [None] * len(header))[:len(header)]
            body.append(r)
            sheet_rows.append(i)
    cells = pd.DataFrame(body, columns=header, dtype=object)
    cells.index = pd.Index(sheet_rows, name="sheet_row")
    cells = cells[[c for c in header
                   if not (c.startswith("column_") and not cells[c].map(_filled).any())]]
    print(f"Sheet read: header on row {start + 1}, {len(cells)} patients, "
          f"{cells.shape[1]} columns")
    if len(cells) != 776:
        print(f"  note: expected 776 patients, found {len(cells)}")
    return cells


def parse_column(cells, name):
    """Numbers out of one column, plus a count of each kind of change. Recover quotes, units
    (mg/dL, mmHg, kg/m2), decimal commas, the word 'zero' and the outcome words
    true/false/yes/no/pos/neg/positive/negative in any case. Not recorded: ?, N/A, null, None,
    missing, -999. Impossible: 0 in glucose, blood pressure, skin thickness, insulin, BMI;
    age below 1 or above 120. Zero pregnancies is real."""
    role = _role(name)
    counts, examples = Counter(), {}

    def note(kind, raw):
        counts[kind] += 1
        ex = examples.setdefault(kind, [])
        if len(ex) < 4 and repr(raw) not in ex:
            ex.append(repr(raw))

    def read(raw):
        if not _filled(raw):
            note("blank as typed", raw)
            return np.nan
        if isinstance(raw, bool):
            note("TRUE/FALSE cell", raw)
            return float(raw)
        if isinstance(raw, (int, float, np.integer, np.floating)):
            v = float(raw)
            if v == -999:
                note("not recorded", raw)
                return np.nan
            return v
        if not isinstance(raw, str):                       # dates and the like
            note("unreadable", raw)
            return np.nan
        t, changed = raw.strip(), False
        if t and (t[0] in QUOTES or t[-1] in QUOTES):
            t = t.strip(QUOTES).strip()
            note("quotes removed", raw)
            changed = True
        if UNIT_RE.search(t):
            t = UNIT_RE.sub("", t).strip()
            note("unit removed", raw)
            changed = True
        low = t.lower()
        if low in MISSING_WORDS or low == "":
            note("not recorded", raw)
            return np.nan
        if low == "zero":
            note("word 'zero'", raw)
            return 0.0
        if low in TRUE_WORDS | FALSE_WORDS:
            if role == OUTCOME:
                note("outcome word", raw)
                return 1.0 if low in TRUE_WORDS else 0.0
            note("unreadable", raw)
            return np.nan
        if re.fullmatch(r"[-+]?\d+,\d+", t):
            t = t.replace(",", ".")
            note("decimal comma", raw)
            changed = True
        try:
            v = float(t)
        except ValueError:
            note("unreadable", raw)
            return np.nan
        if v == -999:
            note("not recorded", raw)
            return np.nan
        if not changed:
            note("number stored as text", raw)
        return v

    def impossible(v):
        if not np.isfinite(v) or v < 0:
            return True
        if role in ZERO_IMPOSSIBLE and v == 0:
            return True
        if role == "age" and (v < 1 or v > 120):
            return True
        return role == OUTCOME and v not in (0.0, 1.0)

    out = np.full(len(cells), np.nan)
    for i, raw in enumerate(cells[name].tolist()):
        v = read(raw)
        if not np.isnan(v) and impossible(v):
            note("impossible value", raw)
            v = np.nan
        out[i] = v
    return pd.Series(out, index=cells.index, name=role), dict(counts), examples


def clean(path):
    """results/clean.csv and results/changes.csv. Exact repeated rows: decide, and say why here.

    Decision: exact repeated rows are dropped, keeping the first copy. Eight measurements,
    several to one decimal and the pedigree score to three, agreeing cell for cell (as typed)
    is what a double entry looks like, not two different patients. Keeping the copies would
    count one patient twice and could put the same patient in both a training and a test set,
    which makes every test score look better than it is."""
    os.makedirs(OUT, exist_ok=True)
    cells = load_cells(path)
    roles = {c: _role(c) for c in cells.columns}
    found = [r for r in roles.values() if r]
    missing = [r for r in FEATURES + [OUTCOME] if r not in found]
    twice = [r for r in set(found) if found.count(r) > 1]
    if missing or twice:
        raise SystemExit(f"Could not match columns. Headers: {list(cells.columns)}; "
                         f"missing {missing}; matched twice {twice}")

    key = cells.apply(lambda col: col.map(_typed_key))
    dup = key.duplicated(keep="first")
    dup_rows = list(cells.index[dup])
    cells = cells[~dup]

    frame = pd.DataFrame(index=cells.index)
    rows = []
    for col in cells.columns:
        if roles[col] is None:
            continue
        values, counts, examples = parse_column(cells, col)
        frame[roles[col]] = values
        for kind, n in sorted(counts.items()):
            rows.append({"column": roles[col], "header_in_sheet": col, "change": kind,
                         "cells": n, "examples": " | ".join(examples[kind])})
    rows.append({"column": "(whole row)", "header_in_sheet": "", "cells": len(dup_rows),
                 "change": "exact repeated row dropped (first copy kept)",
                 "examples": "sheet rows " + ", ".join(map(str, dup_rows))})
    no_outcome = frame[OUTCOME].isna()
    rows.append({"column": "(whole row)", "header_in_sheet": "", "cells": int(no_outcome.sum()),
                 "change": "row dropped: outcome not recorded",
                 "examples": "sheet rows " + ", ".join(map(str, frame.index[no_outcome]))})
    frame = frame.loc[~no_outcome, FEATURES + [OUTCOME]]
    frame[OUTCOME] = frame[OUTCOME].astype(int)

    frame.reset_index().to_csv(os.path.join(OUT, "clean.csv"), index=False)
    changes = pd.DataFrame(rows)
    changes.to_csv(os.path.join(OUT, "changes.csv"), index=False)

    print(f"Exact repeated rows dropped: {len(dup_rows)}; rows without outcome dropped: "
          f"{int(no_outcome.sum())}; patients kept: {len(frame)} "
          f"({frame[OUTCOME].mean():.1%} diabetic)")
    still = frame.duplicated().sum()
    if still:
        print(f"  note: {still} rows match another after cleaning but were typed differently; kept")
    blanks = frame[FEATURES].isna().sum()
    print("Blank inputs after cleaning: " +
          ", ".join(f"{c} {n}" for c, n in blanks.items() if n))
    return frame.reset_index(drop=True)


# --------------------------------------------------------------------------- exploration

def draw_histograms(frame):          # each of the 8 inputs: step histograms for the two outcomes
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, col in zip(axes.flat, FEATURES):
        vals = frame[col].dropna()
        bins = np.histogram_bin_edges(vals, bins=25)
        for k, (lab, c) in enumerate([("no diabetes", HEALTHY_C), ("diabetes", DIABETIC_C)]):
            v = frame.loc[frame[OUTCOME] == k, col].dropna()
            ax.hist(v, bins=bins, histtype="step", density=True, lw=1.8, color=c,
                    label=f"{lab} (n={len(v)})")
        ax.set_title(f"{col}  ({frame[col].isna().sum()} blank)")
        ax.set_yticks([])
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Inputs by outcome (each curve scaled to the same area)")
    _save(fig, "histograms.png")


def draw_prevalence_by_age(frame):   # share with diabetes per age band, patient count on each bar
    d = frame.dropna(subset=["age"])
    band = pd.cut(d["age"], AGE_EDGES, labels=AGE_LABELS, right=False)
    g = d.groupby(band, observed=False)[OUTCOME].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(g.index.astype(str), g["mean"].fillna(0), color=DIABETIC_C, alpha=.8)
    for b, n, m in zip(bars, g["size"], g["mean"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + .01,
                f"n={n}" + ("" if np.isnan(m) else f"\n{m:.0%}"), ha="center", va="bottom", fontsize=9)
    ax.axhline(frame[OUTCOME].mean(), ls="--", c="grey", lw=1, label="all patients")
    ax.set_ylim(0, max(.1, g["mean"].max() * 1.3))
    ax.set_xlabel("age band (years)")
    ax.set_ylabel("share with diabetes")
    ax.legend(frameon=False)
    ax.set_title("Diabetes by age band")
    _save(fig, "prevalence_by_age.png")


def draw_correlation_bubbles(frame): # Spearman matrix incl. outcome: circle area = strength, value written
    cols = FEATURES + [OUTCOME]
    r = frame[cols].corr(method="spearman")
    n = len(cols)
    cmap, norm = plt.get_cmap("RdBu_r"), Normalize(-1, 1)
    fig, ax = plt.subplots(figsize=(9, 8))
    for i in range(n):
        for j in range(n):
            v = r.iat[i, j]
            ax.scatter(j, i, s=abs(v) * 1500, color=cmap(norm(v)), edgecolors="grey", lw=.4)
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > .55 else "black")
    ax.set_xticks(range(n), cols, rotation=45, ha="right")
    ax.set_yticks(range(n), cols)
    ax.set_xlim(-.5, n - .5)
    ax.set_ylim(n - .5, -.5)
    ax.set_aspect("equal")
    ax.grid(alpha=.2)
    fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.8, label="Spearman r")
    ax.set_title("Spearman correlation (pairwise complete patients)")
    _save(fig, "correlation_bubbles.png")


def draw_missing_patterns(frame):    # bar chart of the commonest combinations of blank inputs
    blank = frame[FEATURES].isna()
    label = blank.apply(lambda r: " + ".join(c for c in FEATURES if r[c]) or "nothing blank", axis=1)
    counts = label.value_counts().head(12)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(counts.index, counts.values, color="#636363")
    for i, v in enumerate(counts.values):
        ax.text(v, i, f" {v}", va="center", fontsize=9)
    ax.set_xlabel("patients")
    ax.set_title("Commonest combinations of blank inputs")
    _save(fig, "missing_patterns.png")


# --------------------------------------------------------------------------- modelling

def fill_by_age_band(train_x, other_x):
    """Blanks become the median of the patient's age band, medians learnt from train_x only.
    Used for the forest; XGBoost receives blanks unchanged."""
    overall = train_x.median()
    age_fill = overall["age"]
    med = train_x.groupby(_age_band(train_x, age_fill)).median()
    med = med.reindex(AGE_LABELS).fillna(overall).fillna(0.0)   # empty band -> overall median

    def apply(x):
        fill = med.loc[_age_band(x, age_fill).values]
        fill.index = x.index
        return x.fillna(fill)

    return apply(train_x), apply(other_x)


def tune(model_name, x, y, seed):
    """One hyperparameter at a time by 5-fold log-loss, keeping the simplest value within one
    standard error of the best (forest: max_depth, min_samples_leaf, max_features; XGBoost:
    max_depth, min_child_weight, learning_rate, subsample, with rounds by early stopping on
    log-loss). Returns the settings and the curves."""
    x = x.reset_index(drop=True)
    y = np.asarray(y)
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=seed).split(x, y))
    curves = {}
    if _is_forest(model_name):
        settings = dict(FOREST_START)
        for param, values in FOREST_GRID.items():
            losses = Parallel(n_jobs=N_JOBS)(
                delayed(_forest_fold_loss)({**settings, param: v}, x, y, tr, va, seed)
                for v in values for tr, va in folds)
            losses = np.array(losses).reshape(len(values), len(folds))
            mean, se = losses.mean(1), losses.std(1, ddof=1) / np.sqrt(len(folds))
            pick, best = _one_se(mean, se)
            settings[param] = values[pick]
            curves[param] = {"values": list(values), "mean": mean, "se": se,
                             "chosen": pick, "best": best}
    else:
        settings = dict(XGB_START)
        xv = x.values
        for param, values in XGB_GRID.items():
            res = Parallel(n_jobs=N_JOBS)(
                delayed(_xgb_cv)({**settings, param: v}, xv, y, folds, seed) for v in values)
            mean = np.array([r[0] for r in res])
            se = np.array([r[1] for r in res])
            rounds = [r[2] for r in res]
            pick, best = _one_se(mean, se)
            settings[param] = values[pick]
            settings["n_rounds"] = rounds[pick]
            curves[param] = {"values": list(values), "mean": mean, "se": se,
                             "chosen": pick, "best": best, "rounds": rounds}
    return settings, curves


def choose_cutoffs(y_train, oof_risk):
    """low: the largest cut-off whose out-of-fold NPV below it is still >= NPV_TARGET.
    high: the smallest cut-off whose out-of-fold PPV above it is >= PPV_TARGET."""
    y = np.asarray(y_train)
    r = np.asarray(oof_risk)
    order = np.argsort(r, kind="stable")
    r, y = r[order], y[order]
    n = len(r)
    # Rule out: risk <= low. Candidates are the distinct risks (end of each run of ties).
    last = np.r_[r[1:] != r[:-1], True]
    healthy_below = np.cumsum(y == 0)
    npv = healthy_below / np.arange(1, n + 1)
    ok = last & (npv >= NPV_TARGET)
    low = float(r[ok].max()) if ok.any() else -np.inf
    # Refer: risk >= high. Candidates are the start of each run of ties.
    first = np.r_[True, r[1:] != r[:-1]]
    diabetic_above = np.cumsum((y == 1)[::-1])[::-1]
    ppv = diabetic_above / (n - np.arange(n))
    ok = first & (ppv >= PPV_TARGET)
    high = float(r[ok].min()) if ok.any() else np.inf
    return low, high


def score(y, risk, low, high):
    """NPV and share ruled out, PPV and share referred, grey share, diabetic patients wrongly
    ruled out, ROC-AUC, log-loss, Brier."""
    y = np.asarray(y)
    risk = np.asarray(risk)
    zone = _zones(risk, low, high)
    ro, rf, gr = zone == "rule out", zone == "refer", zone == "grey"
    return {
        "n": len(y),
        "npv": float(np.mean(y[ro] == 0)) if ro.any() else np.nan,
        "ruled_out": float(ro.mean()),
        "ppv": float(np.mean(y[rf] == 1)) if rf.any() else np.nan,
        "referred": float(rf.mean()),
        "grey": float(gr.mean()),
        "missed_diabetic": int(np.sum(y[ro] == 1)),
        "missed_share_of_diabetic": float(np.sum(y[ro] == 1) / max(1, np.sum(y == 1))),
        "roc_auc": float(roc_auc_score(y, risk)),
        "log_loss": _logloss(y, risk),
        "brier": float(brier_score_loss(y, risk)),
    }


METRICS = ["npv", "ruled_out", "ppv", "referred", "grey", "missed_diabetic",
           "missed_share_of_diabetic", "roc_auc", "log_loss", "brier"]


def run_splits(frame):      # both models, both splits, all seeds -> results/runs.csv and summary.csv
    x_all, y_all = frame[FEATURES], frame[OUTCOME].values
    runs, records, showcase = [], [], None
    t0 = time.time()
    for split, share in SPLITS.items():
        for seed in SEEDS:
            tr, te = train_test_split(np.arange(len(frame)), test_size=share,
                                      stratify=y_all, random_state=seed)
            x_tr, y_tr = x_all.iloc[tr].reset_index(drop=True), y_all[tr]
            x_te, y_te = x_all.iloc[te], y_all[te]
            keep = {"risks": {}, "cutoffs": {}, "models": {}, "curves": {}}
            for model in MODELS:
                settings, curves = tune(model, x_tr, y_tr, seed)
                oof = _oof(model, settings, x_tr, y_tr, seed)
                low, high = choose_cutoffs(y_tr, oof)
                fitted = Fitted(model, settings, x_tr, y_tr, seed)
                risk = fitted.risk(x_te)
                m = score(y_te, risk, low, high)
                runs.append({"split": split, "seed": seed, "model": model,
                             "n_train": len(tr), "low": low, "high": high,
                             "oof_log_loss": _logloss(y_tr, oof), **m,
                             "settings": "; ".join(f"{k}={_fmt(v)}" for k, v in settings.items())})
                rec = x_te.copy()
                rec["patient"] = x_te.index
                rec[OUTCOME] = y_te
                rec["risk"] = risk
                rec["zone"] = _zones(risk, low, high)
                rec["model"], rec["split"], rec["seed"] = model, split, seed
                records.append(rec)
                keep["risks"][model], keep["cutoffs"][model] = risk, (low, high)
                keep["models"][model], keep["curves"][model] = fitted, curves
            if showcase is None:
                showcase = {**keep, "x": x_te, "y": y_te, "split": split, "seed": seed}
            print(f"  {split} seed {seed} done  ({time.time() - t0:.0f} s)")

    runs = pd.DataFrame(runs)
    runs.to_csv(os.path.join(OUT, "runs.csv"), index=False)
    g = runs.groupby(["split", "model"], sort=False)
    summary = pd.concat({"mean": g[METRICS].mean(), "sd": g[METRICS].std()}, axis=1)
    summary.columns = [f"{m}_{s}" for s, m in summary.columns]
    summary = summary[[f"{m}_{s}" for m in METRICS for s in ("mean", "sd")]]
    summary["runs_meeting_npv_target"] = g["npv"].apply(lambda v: np.mean(v >= NPV_TARGET))
    summary["runs_meeting_ppv_target"] = g["ppv"].apply(lambda v: np.mean(v >= PPV_TARGET))
    summary.reset_index().to_csv(os.path.join(OUT, "summary.csv"), index=False)
    return {"runs": runs, "summary": summary, "records": records, "showcase": showcase}


def learning_curve(frame):  # fixed test set, TRAIN_SIZES, train and test log-loss -> csv and figure
    x_all, y_all = frame[FEATURES], frame[OUTCOME].values
    pool, te = train_test_split(np.arange(len(frame)), test_size=0.20,
                                stratify=y_all, random_state=0)
    x_te, y_te = x_all.iloc[te], y_all[te]
    rows = []
    for size in TRAIN_SIZES:
        n = min(size, len(pool))
        idx = pool if n == len(pool) else train_test_split(
            pool, train_size=n, stratify=y_all[pool], random_state=0)[0]
        x_tr, y_tr = x_all.iloc[idx].reset_index(drop=True), y_all[idx]
        for model in MODELS:
            settings, curves = tune(model, x_tr, y_tr, 0)
            last = curves[list(curves)[-1]]
            fitted = Fitted(model, settings, x_tr, y_tr, 0)
            rows.append({"model": model, "train_size": n,
                         "train_log_loss": _logloss(y_tr, fitted.risk(x_tr)),
                         "cv_log_loss": float(last["mean"][last["chosen"]]),
                         "test_log_loss": _logloss(y_te, fitted.risk(x_te))})
        print(f"  learning curve: {n} training patients done")
    lc = pd.DataFrame(rows)
    lc.to_csv(os.path.join(OUT, "learning_curve.csv"), index=False)

    base = _logloss(y_te, np.full(len(y_te), y_all[pool].mean()))
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 4.5), sharey=True)
    for ax, model in zip(axes, MODELS):
        d = lc[lc["model"] == model]
        ax.plot(d["train_size"], d["train_log_loss"], "o-", label="training (in-sample)")
        ax.plot(d["train_size"], d["cv_log_loss"], "s--", label="5-fold validation")
        ax.plot(d["train_size"], d["test_log_loss"], "^-", label="fixed test set")
        ax.axhline(base, c="grey", ls=":", label="prevalence only")
        ax.set_title(model)
        ax.set_xlabel("training patients")
        ax.grid(alpha=.3)
    axes[0].set_ylabel("log-loss")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Learning curves (test set: {len(te)} patients, fixed)")
    _save(fig, "learning_curve.png")
    return lc


def draw_tuning_curves(curves):     # the validation curves with the chosen values marked
    ncols = max(len(c) for c in curves.values())
    fig, axes = plt.subplots(len(curves), ncols, figsize=(4 * ncols, 3.6 * len(curves)),
                             squeeze=False)
    for row, (model, params) in enumerate(curves.items()):
        for col in range(ncols):
            ax = axes[row, col]
            if col >= len(params):
                ax.axis("off")
                continue
            param, c = list(params.items())[col]
            pos = np.arange(len(c["values"]))
            ax.errorbar(pos, c["mean"], yerr=c["se"], fmt="o-", c="#444", capsize=3, ms=4)
            ax.axhline(c["mean"][c["best"]] + c["se"][c["best"]], c="grey", ls=":", lw=1,
                       label="best + 1 SE")
            ax.plot(pos[c["best"]], c["mean"][c["best"]], "o", mfc="none", mec="#2b7bba",
                    ms=13, mew=2, label="lowest log-loss")
            ax.plot(pos[c["chosen"]], c["mean"][c["chosen"]], "*", c=DIABETIC_C, ms=16,
                    label="chosen (simplest within 1 SE)")
            ax.set_xticks(pos, [_fmt(v) for v in c["values"]])
            ax.set_xlabel(f"{param}   (simplest → most complex)", fontsize=8)
            ax.set_title(f"{model}: {param}", fontsize=10)
            ax.grid(alpha=.3)
            if col == 0:
                ax.set_ylabel("5-fold log-loss")
                ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Tuning, one setting at a time (81/19 split, seed 0)")
    _save(fig, "tuning_curves.png")


def draw_zones(y, risks, cutoffs):  # risk histogram by outcome with both cut-offs, one panel per model
    y = np.asarray(y)
    fig, axes = plt.subplots(1, len(risks), figsize=(6.5 * len(risks), 4.5), squeeze=False)
    bins = np.linspace(0, 1, 26)
    for ax, (model, risk) in zip(axes[0], risks.items()):
        low, high = cutoffs[model]
        for k, (lab, c) in enumerate([("no diabetes", HEALTHY_C), ("diabetes", DIABETIC_C)]):
            ax.hist(risk[y == k], bins=bins, histtype="stepfilled", alpha=.35, color=c,
                    edgecolor=c, lw=1.5, label=lab)
        z = _zones(risk, low, high)
        top = ax.get_ylim()[1]
        for cut, name in [(low, "low"), (high, "high")]:
            if np.isfinite(cut):
                ax.axvline(cut, c="k", ls="--", lw=1.2)
                ax.text(cut, top * .97, f" {name}={cut:.2f}", fontsize=8, va="top")
        ax.set_title(f"{model}: rule out {np.mean(z == 'rule out'):.0%}, "
                     f"grey {np.mean(z == 'grey'):.0%}, refer {np.mean(z == 'refer'):.0%}",
                     fontsize=10)
        ax.set_xlabel("predicted risk")
        ax.set_ylabel("test patients")
        ax.legend(frameon=False)
    fig.suptitle("Test-set risk with the cut-offs chosen on training data (81/19, seed 0)")
    _save(fig, "zones.png")


def draw_zone_table(y, risks, cutoffs):     # outcome by zone counts as a coloured grid per model
    y = np.asarray(y)
    fig, axes = plt.subplots(1, len(risks), figsize=(5.5 * len(risks), 3.4), squeeze=False)
    for ax, (model, risk) in zip(axes[0], risks.items()):
        z = _zones(risk, *cutoffs[model])
        grid = np.array([[np.sum((y == k) & (z == zone)) for zone in ZONES] for k in (0, 1)])
        ax.imshow(grid, cmap="Blues", vmin=0, vmax=max(1, grid.max()))
        for i in range(2):
            for j in range(3):
                wrong = (i == 1 and j == 0) or (i == 0 and j == 2)
                ax.text(j, i, grid[i, j], ha="center", va="center", fontsize=14,
                        color=DIABETIC_C if wrong else ("white" if grid[i, j] > grid.max() * .6 else "black"),
                        fontweight="bold" if wrong else "normal")
        col_tot = grid.sum(0)
        labels = [f"rule out\nNPV {grid[0, 0] / col_tot[0]:.0%}" if col_tot[0] else "rule out",
                  "grey\n(review)",
                  f"refer\nPPV {grid[1, 2] / col_tot[2]:.0%}" if col_tot[2] else "refer"]
        ax.set_xticks(range(3), labels)
        ax.set_yticks(range(2), ["no diabetes", "diabetes"])
        ax.set_title(model)
    fig.suptitle("Test patients by outcome and zone (red = wrong call), 81/19 seed 0")
    _save(fig, "zone_table.png")


def draw_importance(models, x_test, y_test):  # permutation importance as increase in log-loss
    y_test = np.asarray(y_test)
    rng = np.random.default_rng(0)
    rows = []
    for model, fitted in models.items():
        base = _logloss(y_test, fitted.risk(x_test))
        for f in FEATURES:
            rises = []
            for _ in range(30):
                xp = x_test.copy()
                xp[f] = rng.permutation(xp[f].values)
                rises.append(_logloss(y_test, fitted.risk(xp)) - base)
            rows.append({"model": model, "input": f, "increase_mean": np.mean(rises),
                         "increase_sd": np.std(rises, ddof=1)})
    imp = pd.DataFrame(rows)
    imp.to_csv(os.path.join(OUT, "importance.csv"), index=False)
    fig, axes = plt.subplots(1, len(models), figsize=(6 * len(models), 4.5), squeeze=False)
    for ax, model in zip(axes[0], models):
        d = imp[imp["model"] == model].sort_values("increase_mean")
        ax.barh(d["input"], d["increase_mean"], xerr=d["increase_sd"], color="#6a51a3",
                alpha=.85, capsize=3)
        ax.axvline(0, c="k", lw=.8)
        ax.set_xlabel("increase in test log-loss when shuffled")
        ax.set_title(model)
    fig.suptitle("Permutation importance (81/19 test set, seed 0, 30 shuffles)")
    _save(fig, "importance.png")
    return imp


def wrong_calls(records):
    """results/wrong_calls.csv: median inputs of diabetic patients ruled out and of healthy
    patients referred, beside those of correctly handled ones, over all test sets."""
    d = pd.concat(records, ignore_index=True)
    groups = [
        ("diabetic, ruled out (WRONG)", (d[OUTCOME] == 1) & (d["zone"] == "rule out")),
        ("diabetic, referred (right)", (d[OUTCOME] == 1) & (d["zone"] == "refer")),
        ("healthy, referred (WRONG)", (d[OUTCOME] == 0) & (d["zone"] == "refer")),
        ("healthy, ruled out (right)", (d[OUTCOME] == 0) & (d["zone"] == "rule out")),
    ]
    rows = []
    for model in MODELS:
        for name, mask in groups:
            s = d[mask & (d["model"] == model)]
            rows.append({"model": model, "group": name, "test_appearances": len(s),
                         "distinct_patients": s["patient"].nunique(),
                         "median_risk": s["risk"].median(),
                         **{f: s[f].median() for f in FEATURES}})
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT, "wrong_calls.csv"), index=False)
    return out


# --------------------------------------------------------------------------- main

def _recommend(runs):
    by = runs.groupby("model")
    overall = by[METRICS].mean()
    split_npv = runs.groupby(["model", "split"])["npv"].mean().unstack()
    safe = [m for m in MODELS if (split_npv.loc[m] >= NPV_TARGET).all()]
    pool = safe or MODELS
    ranked = sorted(pool, key=lambda m: overall.loc[m, "grey"])
    pick = ranked[0]
    if len(ranked) > 1 and abs(overall.loc[ranked[0], "grey"] - overall.loc[ranked[1], "grey"]) < 0.01:
        pick = min(ranked[:2], key=lambda m: overall.loc[m, "log_loss"])
    other = [m for m in MODELS if m != pick][0]

    paired = runs.pivot_table(index=["split", "seed"], columns="model", values=["grey", "log_loss", "missed_diabetic"])
    diff_grey = paired["grey"][pick] - paired["grey"][other]
    diff_ll = paired["log_loss"][pick] - paired["log_loss"][other]

    print("\n" + "=" * 78)
    print("TEST-SET RESULTS, mean (sd) over 10 seeds")
    for split in SPLITS:
        print(f"\n  split {split}")
        print(f"  {'':15s}{'NPV':>15s}{'rule out':>15s}{'PPV':>15s}{'refer':>15s}"
              f"{'grey':>15s}{'missed':>10s}{'AUC':>8s}{'logloss':>9s}{'Brier':>8s}")
        for m in MODELS:
            r = runs[(runs["split"] == split) & (runs["model"] == m)]
            f = lambda c: f"{r[c].mean():.3f} ({r[c].std():.3f})"
            print(f"  {m:15s}{f('npv'):>15s}{f('ruled_out'):>15s}{f('ppv'):>15s}{f('referred'):>15s}"
                  f"{f('grey'):>15s}{r['missed_diabetic'].mean():>10.1f}{r['roc_auc'].mean():>8.3f}"
                  f"{r['log_loss'].mean():>9.3f}{r['brier'].mean():>8.3f}")
    print("\n  runs meeting the targets on the test set (of 20):")
    for m in MODELS:
        r = runs[runs["model"] == m]
        print(f"    {m:15s} NPV >= {NPV_TARGET}: {int((r['npv'] >= NPV_TARGET).sum()):2d}   "
              f"PPV >= {PPV_TARGET}: {int((r['ppv'] >= PPV_TARGET).sum()):2d}")

    print("\n" + "=" * 78)
    print(f"RECOMMENDATION: the clinic should use {pick}.")
    if pick in safe:
        print(f"  It keeps the mean test NPV at or above {NPV_TARGET} on both splits "
              f"({', '.join(f'{s}: {split_npv.loc[pick, s]:.3f}' for s in SPLITS)}).")
    else:
        print(f"  Caution: neither model keeps mean test NPV >= {NPV_TARGET} on both splits; "
              f"{pick} is chosen on workload only.")
    print(f"  It sends {overall.loc[pick, 'grey']:.1%} of patients to clinician review against "
          f"{overall.loc[other, 'grey']:.1%} for {other} (paired difference "
          f"{diff_grey.mean():+.1%}, sd {diff_grey.std():.1%}, lower in {int((diff_grey < 0).sum())}/20 runs).")
    print(f"  It rules out {overall.loc[pick, 'ruled_out']:.1%} and refers {overall.loc[pick, 'referred']:.1%}; "
          f"it wrongly rules out {overall.loc[pick, 'missed_diabetic']:.1f} diabetic patients per test set "
          f"({overall.loc[pick, 'missed_share_of_diabetic']:.1%} of them) vs "
          f"{overall.loc[other, 'missed_diabetic']:.1f} for {other}.")
    print(f"  Log-loss {overall.loc[pick, 'log_loss']:.3f} vs {overall.loc[other, 'log_loss']:.3f} "
          f"(paired difference {diff_ll.mean():+.3f}, sd {diff_ll.std():.3f}); ROC-AUC "
          f"{overall.loc[pick, 'roc_auc']:.3f} vs {overall.loc[other, 'roc_auc']:.3f}; Brier "
          f"{overall.loc[pick, 'brier']:.3f} vs {overall.loc[other, 'brier']:.3f}.")
    print("=" * 78)


def main():
    """Run everything, then print which model the clinic should use and the numbers behind it."""
    t0 = time.time()
    path = sys.argv[1] if len(sys.argv) > 1 else "MLNN_assignment_data_2026A.xlsx"
    os.makedirs(OUT, exist_ok=True)
    print("1/5 cleaning")
    frame = clean(path)
    print("2/5 exploration figures")
    draw_histograms(frame)
    draw_prevalence_by_age(frame)
    draw_correlation_bubbles(frame)
    draw_missing_patterns(frame)
    print("3/5 two splits x 10 seeds x 2 models (tuning, cut-offs, testing)")
    result = run_splits(frame)
    print("4/5 learning curve")
    learning_curve(frame)
    print("5/5 result figures")
    show = result["showcase"]
    draw_tuning_curves(show["curves"])
    draw_zones(show["y"], show["risks"], show["cutoffs"])
    draw_zone_table(show["y"], show["risks"], show["cutoffs"])
    draw_importance(show["models"], show["x"], show["y"])
    wc = wrong_calls(result["records"])
    print("\nMedian inputs by how patients were handled (all test sets):")
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.float_format", "{:.2f}".format):
        print(wc.to_string(index=False))
    _recommend(result["runs"])
    print(f"\nFinished in {time.time() - t0:.0f} s; files are in ./{OUT}")


if __name__ == "__main__":
    main()
