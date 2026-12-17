
"""screen.py: Three-way diabetes screening with Random Forest and XGBoost.

Run:
    python screen.py MLNN_assignment_data_2026A.xlsx

All outputs are saved to ./results.

Libraries:
    numpy, pandas, openpyxl, scikit-learn 1.8,
    xgboost 3.2, matplotlib
"""

import os
import sys
import re
import json
import warnings
from collections import Counter

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from openpyxl import load_workbook

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    log_loss,
    brier_score_loss,
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
)
from sklearn.inspection import permutation_importance

from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

# ============================================================
# Configuration
# ============================================================

NPV_TARGET = 0.93
PPV_TARGET = 0.70

SPLITS = {
    "81/19": 0.19,
    "63/37": 0.37,
}

SEEDS = range(10)

TRAIN_SIZES = [200, 300, 400, 500, 614]

RESULTS = "results"

os.makedirs(RESULTS, exist_ok=True)

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET = "Outcome"

CHANGE_COLUMNS = [
    "converted",
    "quotes_removed",
    "units_removed",
    "decimal_commas",
    "words_converted",
    "not_recorded",
    "impossible",
]

METRIC_COLUMNS = [
    "NPV",
    "ruled_out_share",
    "PPV",
    "referred_share",
    "grey_share",
    "diabetic_wrongly_ruled_out",
    "ROC_AUC",
    "log_loss",
    "Brier",
]


# ============================================================
# Header normalization
# ============================================================

def normalize_key(value):

    value = str(value).strip().lower()
    value = value.replace("²", "2")

    return re.sub(
        r"[^a-z0-9]",
        "",
        value,
    )


HEADER_ALIASES = {
    "pregnancies": "Pregnancies",
    "pregnancy": "Pregnancies",

    "glucose": "Glucose",
    "glucoselevel": "Glucose",
    "glucoselevelmgdl": "Glucose",

    "bloodpressure": "BloodPressure",
    "bloodpressuremmhg": "BloodPressure",
    "bp": "BloodPressure",

    "skinthickness": "SkinThickness",

    "insulin": "Insulin",
    "insulinmuu ml": "Insulin",
    "insulinmuuml": "Insulin",
    "insulinmuml": "Insulin",

    "bmi": "BMI",
    "bodymassindex": "BMI",

    "diabetespedigreefunction": "DiabetesPedigreeFunction",
    "diabetespedigreefunc": "DiabetesPedigreeFunction",
    "diabetespedigree": "DiabetesPedigreeFunction",

    "age": "Age",

    "outcome": "Outcome",
    "outcometarget": "Outcome",
    "target": "Outcome",
    "diabetes": "Outcome",
}


def normalize_name(name):

    key = normalize_key(name)

    return HEADER_ALIASES.get(
        key,
        str(name).strip(),
    )


# ============================================================
# Excel loading
# ============================================================

def load_cells(path):
    """Read the original worksheet without automatic NA conversion."""

    workbook = load_workbook(
        path,
        read_only=True,
        data_only=True,
    )

    sheet = workbook.active

    rows = list(
        sheet.iter_rows(values_only=True)
    )

    workbook.close()

    header_index = None

    for i, row in enumerate(rows):

        normalized = {
            normalize_name(value)
            for value in row
            if value is not None
        }

        if (
            "Glucose" in normalized
            and "Outcome" in normalized
            and "Age" in normalized
        ):
            header_index = i
            break

    if header_index is None:

        raise ValueError(
            "Could not locate the Excel header row. "
            f"First five rows: {rows[:5]}"
        )

    headers = [
        normalize_name(value)
        if value is not None
        else f"Unnamed_{i}"
        for i, value in enumerate(rows[header_index])
    ]

    if len(headers) != len(set(headers)):
        raise ValueError(
            f"Duplicate normalized headers: {headers}"
        )

    data = []

    for row in rows[header_index + 1:]:

        values = list(row[:len(headers)])

        values.extend(
            [None] * (len(headers) - len(values))
        )

        if all(value is None for value in values):
            continue

        data.append(values)

    frame = pd.DataFrame(
        data,
        columns=headers,
        dtype=object,
    )

    required = FEATURES + [TARGET]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}. "
            f"Detected: {list(frame.columns)}"
        )

    return frame[required]


# ============================================================
# Parsing
# ============================================================

def parse_column(cells, name):

    series = pd.Series(
        cells,
        dtype=object,
    )

    counts = Counter({
        key: 0
        for key in CHANGE_COLUMNS
    })

    result = []

    not_recorded = {
        "", "?", "n/a", "na", "null",
        "none", "missing", "-999",
    }

    outcome_words = {
        "true": 1,
        "yes": 1,
        "pos": 1,
        "positive": 1,
        "false": 0,
        "no": 0,
        "neg": 0,
        "negative": 0,
    }

    units = [
        "mg/dl",
        "mmhg",
        "kg/m2",
        "kg/m²",
        "mu u/ml",
        "muu/ml",
        "mu/ml",
        "u/ml",
    ]

    for original in series:

        if original is None:
            result.append(np.nan)
            counts["not_recorded"] += 1
            continue

        if pd.isna(original):
            result.append(np.nan)
            counts["not_recorded"] += 1
            continue

        value = original
        changed = False

        if isinstance(value, str):

            value = value.strip()

            if (
                len(value) >= 2
                and value[0] == value[-1]
                and value[0] in ("'", '"')
            ):

                value = value[1:-1].strip()
                counts["quotes_removed"] += 1
                changed = True

            lower = value.lower().strip()

            if lower in not_recorded:
                result.append(np.nan)
                counts["not_recorded"] += 1
                continue

            if name == TARGET and lower in outcome_words:

                result.append(
                    float(outcome_words[lower])
                )

                counts["words_converted"] += 1
                counts["converted"] += 1

                continue

            if lower == "zero":

                value = "0"
                counts["words_converted"] += 1
                changed = True

            for unit in units:

                if re.search(
                    re.escape(unit),
                    value,
                    flags=re.IGNORECASE,
                ):

                    value = re.sub(
                        re.escape(unit),
                        "",
                        value,
                        flags=re.IGNORECASE,
                    ).strip()

                    counts["units_removed"] += 1
                    changed = True

            if "," in value and "." not in value:

                if value.count(",") == 1:

                    value = value.replace(",", ".")

                    counts["decimal_commas"] += 1
                    changed = True

            value = value.strip()

        try:
            number = float(value)

        except (ValueError, TypeError):
            result.append(np.nan)
            counts["not_recorded"] += 1
            continue

        if changed:
            counts["converted"] += 1

        impossible = False

        if name in {
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
        } and number == 0:

            impossible = True

        if name == "Age" and (
            number < 1 or number > 120
        ):
            impossible = True

        if name == TARGET and number not in (0, 1):

            result.append(np.nan)
            counts["impossible"] += 1
            continue

        if impossible:

            number = np.nan
            counts["impossible"] += 1

        result.append(number)

    return (
        pd.Series(
            result,
            index=series.index,
            dtype=float,
        ),
        dict(counts),
    )


# ============================================================
# Cleaning
# ============================================================

def clean(path):

    raw = load_cells(path)

    frame = pd.DataFrame(
        index=raw.index
    )

    changes = []

    for column in FEATURES + [TARGET]:

        parsed, counts = parse_column(
            raw[column],
            column,
        )

        frame[column] = parsed

        changes.append({
            "column": column,
            **counts,
        })

    frame = frame.dropna(
        subset=[TARGET]
    ).copy()

    frame[TARGET] = frame[TARGET].astype(int)

    if not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Outcome must be binary.")

    # Exact duplicates are retained because there is no patient
    # identifier proving that identical records are the same person.

    frame.to_csv(
        os.path.join(RESULTS, "clean.csv"),
        index=False,
    )

    pd.DataFrame(changes).to_csv(
        os.path.join(RESULTS, "changes.csv"),
        index=False,
    )

    print("\nDATA CLEANING")
    print("-" * 55)
    print("Patients:", len(frame))
    print("Diabetes prevalence:", round(frame[TARGET].mean(), 4))
    print("\nMissing values:")
    print(frame.isna().sum().to_string())

    return frame.reset_index(drop=True)


# ============================================================
# Plot utilities
# ============================================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        os.path.join(RESULTS, filename),
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# Exploratory plots
# ============================================================

def draw_histograms(frame):

    fig, axes = plt.subplots(
        2, 4,
        figsize=(16, 9),
    )

    for ax, feature in zip(
        axes.flat,
        FEATURES,
    ):

        for outcome, label in [
            (0, "Healthy"),
            (1, "Diabetic"),
        ]:

            values = frame.loc[
                frame[TARGET] == outcome,
                feature,
            ].dropna()

            if len(values):

                ax.hist(
                    values,
                    bins=20,
                    density=True,
                    histtype="step",
                    linewidth=1.8,
                    label=label,
                )

        ax.set_title(feature)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Input distributions by diabetes outcome"
    )

    save_figure(
        fig,
        "histograms.png",
    )


def draw_prevalence_by_age(frame):

    bins = [0, 25, 35, 45, 55, 65, 75, 121]

    labels = [
        "1-24", "25-34", "35-44",
        "45-54", "55-64", "65-74", "75+",
    ]

    data = frame.copy()

    data["AgeBand"] = pd.cut(
        data["Age"],
        bins=bins,
        labels=labels,
        right=False,
    )

    grouped = data.groupby(
        "AgeBand",
        observed=False,
    )[TARGET].agg(
        ["mean", "count"]
    )

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.bar(
        grouped.index.astype(str),
        grouped["mean"].fillna(0),
    )

    for bar, count in zip(
        bars,
        grouped["count"],
    ):

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.015,
            f"n={count}",
            ha="center",
            fontsize=9,
        )

    ax.set_ylim(0, 1)
    ax.set_xlabel("Age band")
    ax.set_ylabel("Diabetes prevalence")
    ax.set_title("Diabetes prevalence by age")

    save_figure(
        fig,
        "prevalence_by_age.png",
    )


def draw_correlation_bubbles(frame):

    corr = frame[
        FEATURES + [TARGET]
    ].corr(method="spearman")

    fig, ax = plt.subplots(figsize=(11, 9))

    values = corr.values
    n = len(corr)

    for i in range(n):
        for j in range(n):

            value = values[i, j]

            if not np.isfinite(value):
                continue

            ax.scatter(
                j,
                i,
                s=1400 * abs(value),
                alpha=0.65,
            )

            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8,
            )

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))

    ax.set_xticklabels(
        corr.columns,
        rotation=45,
        ha="right",
    )

    ax.set_yticklabels(corr.index)

    ax.set_title(
        "Spearman correlation bubble matrix"
    )

    save_figure(
        fig,
        "correlation_bubbles.png",
    )


def draw_missing_patterns(frame):

    missing = frame[FEATURES].isna()

    patterns = (
        missing.astype(int)
        .astype(str)
        .agg("".join, axis=1)
    )

    common = patterns.value_counts().head(15)

    labels = []

    for pattern in common.index:

        names = [
            FEATURES[i]
            for i, value in enumerate(pattern)
            if value == "1"
        ]

        labels.append(
            ", ".join(names)
            if names else "Complete"
        )

    fig, ax = plt.subplots(figsize=(13, 7))

    ax.barh(
        range(len(common)),
        common.values,
    )

    ax.set_yticks(range(len(common)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()

    ax.set_xlabel("Patient count")
    ax.set_title("Common missing-data patterns")

    save_figure(
        fig,
        "missing_patterns.png",
    )


# ============================================================
# Age-band imputation
# ============================================================

def fill_by_age_band(train_x, other_x):

    train = train_x.copy().reset_index(drop=True)
    other = other_x.copy().reset_index(drop=True)

    bins = [0, 25, 35, 45, 55, 65, 75, 121]

    train_band = pd.cut(
        train["Age"],
        bins=bins,
        right=False,
    )

    other_band = pd.cut(
        other["Age"],
        bins=bins,
        right=False,
    )

    global_medians = train.median()

    band_medians = train.groupby(
        train_band,
        observed=False,
    ).median()

    # Age itself uses the global training median.
    train["Age"] = train["Age"].fillna(
        global_medians["Age"]
    )

    other["Age"] = other["Age"].fillna(
        global_medians["Age"]
    )

    for feature in FEATURES:

        if feature == "Age":
            continue

        for band in band_medians.index:

            median = band_medians.loc[
                band,
                feature,
            ]

            if pd.isna(median):
                median = global_medians[feature]

            train_mask = (
                (train_band == band)
                & train[feature].isna()
            )

            other_mask = (
                (other_band == band)
                & other[feature].isna()
            )

            train.loc[
                train_mask,
                feature,
            ] = median

            other.loc[
                other_mask,
                feature,
            ] = median

        train[feature] = train[feature].fillna(
            global_medians[feature]
        )

        other[feature] = other[feature].fillna(
            global_medians[feature]
        )

    return train, other


# ============================================================
# Model creation
# ============================================================

def make_model(model_name, params, seed, rounds=None):

    if model_name == "Random Forest":

        return RandomForestClassifier(
            n_estimators=120,
            max_depth=params.get("max_depth"),
            min_samples_leaf=params.get("min_samples_leaf", 2),
            max_features=params.get("max_features", "sqrt"),
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
        )

    return XGBClassifier(
        n_estimators=rounds or 80,
        max_depth=params.get("max_depth", 3),
        min_child_weight=params.get("min_child_weight", 3),
        learning_rate=params.get("learning_rate", 0.05),
        subsample=params.get("subsample", 0.85),
        colsample_bytree=0.9,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
        verbosity=0,
    )


# ============================================================
# Tuning
# ============================================================

def tune(model_name, x, y, seed):

    x = x.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    if model_name == "Random Forest":

        grid = {
            "max_depth": [None, 6, 10],
            "min_samples_leaf": [1, 3],
            "max_features": ["sqrt", 0.8],
        }

        params = {
            "max_depth": None,
            "min_samples_leaf": 2,
            "max_features": "sqrt",
        }

        rounds = None

    else:

        grid = {
            "max_depth": [2, 4],
            "min_child_weight": [1, 4],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.75, 1.0],
        }

        params = {
            "max_depth": 3,
            "min_child_weight": 3,
            "learning_rate": 0.05,
            "subsample": 0.85,
        }

        rounds = 80

    curves = []

    def evaluate(candidate, n_rounds):

        losses = []

        for train_idx, val_idx in cv.split(x, y):

            model = make_model(
                model_name,
                candidate,
                seed,
                n_rounds,
            )

            model.fit(
                x.iloc[train_idx],
                y.iloc[train_idx],
            )

            probability = model.predict_proba(
                x.iloc[val_idx]
            )[:, 1]

            losses.append(
                log_loss(
                    y.iloc[val_idx],
                    np.clip(
                        probability,
                        1e-7,
                        1 - 1e-7,
                    ),
                    labels=[0, 1],
                )
            )

        return np.asarray(losses)

    for parameter, values in grid.items():

        candidates = []

        for value in values:

            candidate = params.copy()
            candidate[parameter] = value

            losses = evaluate(
                candidate,
                rounds,
            )

            mean = losses.mean()

            se = (
                losses.std(ddof=1)
                / np.sqrt(len(losses))
            )

            candidates.append({
                "value": value,
                "mean": mean,
                "se": se,
            })

            curves.append({
                "model": model_name,
                "parameter": parameter,
                "value": str(value),
                "log_loss": mean,
                "standard_error": se,
            })

        best = min(
            candidates,
            key=lambda item: item["mean"],
        )

        threshold = best["mean"] + best["se"]

        acceptable = [
            item
            for item in candidates
            if item["mean"] <= threshold
        ]

        params[parameter] = acceptable[0]["value"]

    if model_name == "XGBoost":

        round_results = []

        for n_rounds in [40, 80, 120]:

            losses = evaluate(
                params,
                n_rounds,
            )

            mean = losses.mean()

            se = (
                losses.std(ddof=1)
                / np.sqrt(len(losses))
            )

            round_results.append({
                "rounds": n_rounds,
                "mean": mean,
                "se": se,
            })

            curves.append({
                "model": model_name,
                "parameter": "n_estimators",
                "value": str(n_rounds),
                "log_loss": mean,
                "standard_error": se,
            })

        best = min(
            round_results,
            key=lambda item: item["mean"],
        )

        threshold = best["mean"] + best["se"]

        rounds = min(
            item["rounds"]
            for item in round_results
            if item["mean"] <= threshold
        )

    return params, curves, rounds


# ============================================================
# OOF predictions
# ============================================================

def get_oof(model_name, x, y, seed, params, rounds):

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )

    oof = np.zeros(len(y))

    for train_idx, val_idx in cv.split(x, y):

        model = make_model(
            model_name,
            params,
            seed,
            rounds,
        )

        model.fit(
            x.iloc[train_idx],
            y.iloc[train_idx],
        )

        oof[val_idx] = model.predict_proba(
            x.iloc[val_idx]
        )[:, 1]

    return oof


# ============================================================
# Cutoff selection
# ============================================================

def choose_cutoffs(y_train, oof_risk):

    y = np.asarray(y_train).astype(int)
    risk = np.asarray(oof_risk)

    candidates = np.unique(
        np.concatenate(
            ([0.0], risk, [1.0])
        )
    )

    low = 0.0
    high = 1.0

    valid_low = []

    for threshold in candidates:

        selected = risk < threshold

        if selected.sum() == 0:
            continue

        npv = np.mean(
            y[selected] == 0
        )

        if npv >= NPV_TARGET:
            valid_low.append(threshold)

    if valid_low:
        low = float(max(valid_low))

    valid_high = []

    for threshold in candidates:

        selected = risk >= threshold

        if selected.sum() == 0:
            continue

        ppv = np.mean(
            y[selected] == 1
        )

        if ppv >= PPV_TARGET:
            valid_high.append(threshold)

    if valid_high:
        high = float(min(valid_high))

    if low >= high:

        midpoint = (low + high) / 2

        low = max(0.0, midpoint - 1e-6)
        high = min(1.0, midpoint + 1e-6)

    return float(low), float(high)


# ============================================================
# Scoring
# ============================================================

def score(y, risk, low, high):

    y = np.asarray(y).astype(int)
    risk = np.asarray(risk)

    ruled_out = risk < low
    referred = risk >= high

    grey = ~(ruled_out | referred)

    npv = (
        np.mean(y[ruled_out] == 0)
        if ruled_out.any()
        else np.nan
    )

    ppv = (
        np.mean(y[referred] == 1)
        if referred.any()
        else np.nan
    )

    return {
        "NPV": npv,
        "ruled_out_share": ruled_out.mean(),
        "PPV": ppv,
        "referred_share": referred.mean(),
        "grey_share": grey.mean(),

        "diabetic_wrongly_ruled_out": int(
            np.sum(
                ruled_out & (y == 1)
            )
        ),

        "ROC_AUC": roc_auc_score(y, risk),

        "log_loss": log_loss(
            y,
            np.clip(
                risk,
                1e-7,
                1 - 1e-7,
            ),
            labels=[0, 1],
        ),

        "Brier": brier_score_loss(
            y,
            risk,
        ),
    }


# ============================================================
# Wrong-call audit
# ============================================================

def wrong_calls(records):

    frame = pd.DataFrame(records)

    if frame.empty:
        return

    results = []

    categories = [
        (
            "Diabetic ruled out",
            lambda d: (
                (d[TARGET] == 1)
                & (d["zone"] == "RULE OUT")
            ),
        ),
        (
            "Healthy referred",
            lambda d: (
                (d[TARGET] == 0)
                & (d["zone"] == "REFER")
            ),
        ),
        (
            "Diabetic correctly handled",
            lambda d: (
                (d[TARGET] == 1)
                & (d["zone"].isin(["REFER", "GREY"]))
            ),
        ),
        (
            "Healthy correctly handled",
            lambda d: (
                (d[TARGET] == 0)
                & (d["zone"].isin(["RULE OUT", "GREY"]))
            ),
        ),
    ]

    for model in frame["model"].unique():

        subset = frame[
            frame["model"] == model
        ]

        for category, condition in categories:

            selected = subset.loc[
                condition(subset),
                FEATURES,
            ]

            row = {
                "model": model,
                "category": category,
                "patient_count": len(selected),
            }

            medians = selected.median(
                numeric_only=True
            )

            for feature in FEATURES:
                row[feature] = medians.get(
                    feature,
                    np.nan,
                )

            results.append(row)

    pd.DataFrame(results).to_csv(
        os.path.join(RESULTS, "wrong_calls.csv"),
        index=False,
    )


# ============================================================
# Repeated train/test experiments
# ============================================================

def run_splits(frame):

    records = []
    all_curves = []
    wrong_records = []

    for split_name, test_size in SPLITS.items():

        for seed in SEEDS:

            train_idx, test_idx = train_test_split(
                np.arange(len(frame)),
                test_size=test_size,
                stratify=frame[TARGET],
                random_state=seed,
            )

            train = frame.iloc[
                train_idx
            ].reset_index(drop=True)

            test = frame.iloc[
                test_idx
            ].reset_index(drop=True)

            y_train = train[TARGET]
            y_test = test[TARGET]

            raw_train = train[FEATURES]
            raw_test = test[FEATURES]

            forest_train, forest_test = fill_by_age_band(
                raw_train,
                raw_test,
            )

            for model_name in [
                "Random Forest",
                "XGBoost",
            ]:

                if model_name == "Random Forest":

                    x_train = forest_train
                    x_test = forest_test

                else:

                    x_train = raw_train
                    x_test = raw_test

                params, curves, rounds = tune(
                    model_name,
                    x_train,
                    y_train,
                    seed,
                )

                all_curves.extend(curves)

                oof = get_oof(
                    model_name,
                    x_train,
                    y_train,
                    seed,
                    params,
                    rounds,
                )

                low, high = choose_cutoffs(
                    y_train,
                    oof,
                )

                model = make_model(
                    model_name,
                    params,
                    seed,
                    rounds,
                )

                model.fit(
                    x_train,
                    y_train,
                )

                risk = model.predict_proba(
                    x_test
                )[:, 1]

                metrics = score(
                    y_test,
                    risk,
                    low,
                    high,
                )

                records.append({
                    "split": split_name,
                    "seed": seed,
                    "model": model_name,
                    "low_cutoff": low,
                    "high_cutoff": high,
                    "params": json.dumps(params),
                    "rounds": rounds,
                    **metrics,
                })

                zones = np.where(
                    risk < low,
                    "RULE OUT",
                    np.where(
                        risk >= high,
                        "REFER",
                        "GREY",
                    ),
                )

                for i in range(len(y_test)):

                    record = {
                        "split": split_name,
                        "seed": seed,
                        "model": model_name,
                        TARGET: int(y_test.iloc[i]),
                        "risk": float(risk[i]),
                        "zone": zones[i],
                    }

                    record.update(
                        test.iloc[i][FEATURES].to_dict()
                    )

                    wrong_records.append(record)

                print(
                    f"{split_name} | seed {seed:02d} | "
                    f"{model_name:14s} | "
                    f"LogLoss={metrics['log_loss']:.4f} | "
                    f"AUC={metrics['ROC_AUC']:.4f}"
                )

    runs = pd.DataFrame(records)

    runs.to_csv(
        os.path.join(RESULTS, "runs.csv"),
        index=False,
    )

    # FIX: Explicitly aggregate numeric columns only.
    numeric_columns = [
        column
        for column in METRIC_COLUMNS
        if column in runs.columns
    ]

    summary = (
        runs.groupby(
            ["split", "model"]
        )[numeric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )

    summary.to_csv(
        os.path.join(RESULTS, "summary.csv"),
        index=False,
    )

    pd.DataFrame(all_curves).to_csv(
        os.path.join(RESULTS, "tuning_curves.csv"),
        index=False,
    )

    wrong_calls(wrong_records)

    return runs


# ============================================================
# Learning curve
# ============================================================

def learning_curve(frame):

    train_idx, test_idx = train_test_split(
        np.arange(len(frame)),
        test_size=0.20,
        stratify=frame[TARGET],
        random_state=42,
    )

    train = frame.iloc[
        train_idx
    ].reset_index(drop=True)

    test = frame.iloc[
        test_idx
    ].reset_index(drop=True)

    y_train = train[TARGET]
    y_test = test[TARGET]

    raw_train = train[FEATURES]
    raw_test = test[FEATURES]

    forest_train, forest_test = fill_by_age_band(
        raw_train,
        raw_test,
    )

    results = []

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 5),
    )

    for index, model_name in enumerate([
        "Random Forest",
        "XGBoost",
    ]):

        if model_name == "Random Forest":

            x_train = forest_train
            x_test = forest_test

        else:

            x_train = raw_train
            x_test = raw_test

        params, _, rounds = tune(
            model_name,
            x_train,
            y_train,
            42,
        )

        sizes = [
            size
            for size in TRAIN_SIZES
            if size <= len(x_train)
        ]

        training_losses = []
        testing_losses = []
        actual_sizes = []

        for size in sizes:

            # Preserve the requested sample size.
            # train_test_split with train_size=size is stratified.
            sample_idx, _ = train_test_split(
                np.arange(len(x_train)),
                train_size=size,
                stratify=y_train,
                random_state=42 + size,
            )

            model = make_model(
                model_name,
                params,
                42,
                rounds,
            )

            model.fit(
                x_train.iloc[sample_idx],
                y_train.iloc[sample_idx],
            )

            train_probability = model.predict_proba(
                x_train.iloc[sample_idx]
            )[:, 1]

            test_probability = model.predict_proba(
                x_test
            )[:, 1]

            train_loss = log_loss(
                y_train.iloc[sample_idx],
                train_probability,
                labels=[0, 1],
            )

            test_loss = log_loss(
                y_test,
                test_probability,
                labels=[0, 1],
            )

            training_losses.append(train_loss)
            testing_losses.append(test_loss)
            actual_sizes.append(len(sample_idx))

            results.append({
                "model": model_name,
                "training_size": len(sample_idx),
                "training_log_loss": train_loss,
                "test_log_loss": test_loss,
            })

        ax = axes[index]

        ax.plot(
            actual_sizes,
            training_losses,
            marker="o",
            label="Training",
        )

        ax.plot(
            actual_sizes,
            testing_losses,
            marker="o",
            label="Test",
        )

        ax.set_title(model_name)
        ax.set_xlabel("Training sample size")
        ax.set_ylabel("Log-loss")
        ax.legend()
        ax.grid(alpha=0.3)

    save_figure(
        fig,
        "learning_curve.png",
    )

    pd.DataFrame(results).to_csv(
        os.path.join(RESULTS, "learning_curve.csv"),
        index=False,
    )


# ============================================================
# Tuning curves
# ============================================================

def draw_tuning_curves(curves):

    data = pd.DataFrame(curves)

    if data.empty:
        return

    groups = list(
        data.groupby(
            ["model", "parameter"],
            sort=False,
        )
    )

    fig, axes = plt.subplots(
        len(groups),
        1,
        figsize=(10, max(5, 3 * len(groups))),
    )

    axes = np.atleast_1d(axes)

    for ax, ((model, parameter), group) in zip(
        axes,
        groups,
    ):

        group = group.reset_index(drop=True)

        values = group["log_loss"].to_numpy(
            dtype=float
        )

        errors = group["standard_error"].fillna(
            0
        ).to_numpy(dtype=float)

        ax.errorbar(
            range(len(group)),
            values,
            yerr=errors,
            marker="o",
            capsize=3,
        )

        if np.isfinite(values).any():

            best = int(np.nanargmin(values))

            ax.scatter(
                best,
                values[best],
                marker="*",
                s=150,
            )

        ax.set_xticks(range(len(group)))

        ax.set_xticklabels(
            group["value"],
            rotation=25,
        )

        ax.set_title(
            f"{model}: {parameter}"
        )

        ax.set_ylabel("CV log-loss")
        ax.grid(alpha=0.3)

    save_figure(
        fig,
        "tuning_curves.png",
    )


# ============================================================
# Risk-zone figure
# ============================================================

def draw_zones(y, risks, cutoffs):

    models = list(risks.keys())

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(7 * len(models), 5),
    )

    axes = np.atleast_1d(axes)

    y = np.asarray(y)

    for ax, model in zip(axes, models):

        risk = np.asarray(risks[model])

        for outcome, label in [
            (0, "Healthy"),
            (1, "Diabetic"),
        ]:

            selected = risk[y == outcome]

            if len(selected):

                ax.hist(
                    selected,
                    bins=25,
                    density=True,
                    alpha=0.4,
                    label=label,
                )

        low, high = cutoffs[model]

        ax.axvline(
            low,
            linestyle="--",
            linewidth=2,
            label="Rule-out cutoff",
        )

        ax.axvline(
            high,
            linestyle="--",
            linewidth=2,
            label="Refer cutoff",
        )

        ax.set_title(model)
        ax.set_xlabel("Predicted diabetes risk")
        ax.set_ylabel("Density")
        ax.legend()

    save_figure(
        fig,
        "risk_zones.png",
    )


# ============================================================
# Zone-count figure
# ============================================================

def draw_zone_table(y, risks, cutoffs):

    models = list(risks.keys())

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(7 * len(models), 5),
    )

    axes = np.atleast_1d(axes)

    y = np.asarray(y)

    for ax, model in zip(axes, models):

        low, high = cutoffs[model]

        risk = np.asarray(risks[model])

        zones = np.where(
            risk < low,
            "RULE OUT",
            np.where(
                risk >= high,
                "REFER",
                "GREY",
            ),
        )

        matrix = np.zeros(
            (2, 3),
            dtype=int,
        )

        for outcome in (0, 1):

            for j, zone in enumerate([
                "RULE OUT",
                "GREY",
                "REFER",
            ]):

                matrix[outcome, j] = np.sum(
                    (y == outcome)
                    & (zones == zone)
                )

        ax.imshow(
            matrix,
            aspect="auto",
        )

        for i in range(2):
            for j in range(3):

                ax.text(
                    j,
                    i,
                    str(matrix[i, j]),
                    ha="center",
                    va="center",
                    fontsize=12,
                )

        ax.set_xticks(range(3))

        ax.set_xticklabels([
            "RULE OUT",
            "GREY",
            "REFER",
        ])

        ax.set_yticks(range(2))

        ax.set_yticklabels([
            "Healthy",
            "Diabetic",
        ])

        ax.set_title(model)

    save_figure(
        fig,
        "zone_table.png",
    )


# ============================================================
# Permutation importance
# ============================================================

def draw_importance(models, x_test, y_test):

    records = []

    fig, axes = plt.subplots(
        1,
        len(models),
        figsize=(8 * len(models), 6),
    )

    axes = np.atleast_1d(axes)

    for ax, (name, model) in zip(
        axes,
        models.items(),
    ):

        result = permutation_importance(
            model,
            x_test[name],
            y_test,
            scoring="neg_log_loss",
            n_repeats=5,
            random_state=42,
            n_jobs=-1,
        )

        order = np.argsort(
            result.importances_mean
        )

        ax.barh(
            np.array(FEATURES)[order],
            result.importances_mean[order],
            xerr=result.importances_std[order],
        )

        ax.set_title(name)

        ax.set_xlabel(
            "Increase in log-loss"
        )

        for feature, mean, std in zip(
            FEATURES,
            result.importances_mean,
            result.importances_std,
        ):

            records.append({
                "model": name,
                "feature": feature,
                "importance": mean,
                "standard_deviation": std,
            })

    save_figure(
        fig,
        "permutation_importance.png",
    )

    pd.DataFrame(records).to_csv(
        os.path.join(
            RESULTS,
            "permutation_importance.csv",
        ),
        index=False,
    )


# ============================================================
# Main
# ============================================================

def main():

    if len(sys.argv) < 2:

        print(
            "Usage: python screen.py "
            "MLNN_assignment_data_2026A.xlsx"
        )

        sys.exit(1)

    print("=" * 65)
    print("THREE-WAY DIABETES SCREENING")
    print("=" * 65)

    frame = clean(sys.argv[1])

    print("\nGenerating exploratory plots...")

    draw_histograms(frame)
    draw_prevalence_by_age(frame)
    draw_correlation_bubbles(frame)
    draw_missing_patterns(frame)

    print("\nRunning repeated experiments...")

    runs = run_splits(frame)

    print("\nGenerating learning curves...")

    learning_curve(frame)

    print("\nGenerating tuning curves...")

    tuning_path = os.path.join(
        RESULTS,
        "tuning_curves.csv",
    )

    if os.path.exists(tuning_path):

        curves = pd.read_csv(tuning_path)

        draw_tuning_curves(
            curves.to_dict("records")
        )

    # Independent fixed holdout for detailed figures.
    train_idx, test_idx = train_test_split(
        np.arange(len(frame)),
        test_size=0.20,
        stratify=frame[TARGET],
        random_state=42,
    )

    train = frame.iloc[
        train_idx
    ].reset_index(drop=True)

    test = frame.iloc[
        test_idx
    ].reset_index(drop=True)

    y_train = train[TARGET]
    y_test = test[TARGET]

    raw_train = train[FEATURES]
    raw_test = test[FEATURES]

    forest_train, forest_test = fill_by_age_band(
        raw_train,
        raw_test,
    )

    models = {}
    x_test_data = {}
    risks = {}
    cutoffs = {}

    for name, x_train, x_test in [
        (
            "Random Forest",
            forest_train,
            forest_test,
        ),
        (
            "XGBoost",
            raw_train,
            raw_test,
        ),
    ]:

        params, _, rounds = tune(
            name,
            x_train,
            y_train,
            42,
        )

        oof = get_oof(
            name,
            x_train,
            y_train,
            42,
            params,
            rounds,
        )

        low, high = choose_cutoffs(
            y_train,
            oof,
        )

        model = make_model(
            name,
            params,
            42,
            rounds,
        )

        model.fit(
            x_train,
            y_train,
        )

        risk = model.predict_proba(
            x_test
        )[:, 1]

        models[name] = model
        x_test_data[name] = x_test
        risks[name] = risk
        cutoffs[name] = (low, high)

        metrics = score(
            y_test,
            risk,
            low,
            high,
        )

        print(f"\n{name} fixed holdout:")

        for metric, value in metrics.items():

            if isinstance(value, (float, np.floating)):

                print(
                    f"  {metric}: "
                    f"{value:.4f}"
                    if np.isfinite(value)
                    else f"  {metric}: unavailable"
                )

            else:

                print(
                    f"  {metric}: {value}"
                )

    print("\nGenerating screening-zone figures...")

    draw_zones(
        y_test,
        risks,
        cutoffs,
    )

    draw_zone_table(
        y_test,
        risks,
        cutoffs,
    )

    print("\nCalculating permutation importance...")

    draw_importance(
        models,
        x_test_data,
        y_test,
    )

    # ========================================================
    # FIX: Numeric-only model comparison
    # ========================================================

    print("\nFINAL MODEL COMPARISON")
    print("-" * 65)

    numeric_columns = [
        column
        for column in METRIC_COLUMNS
        if column in runs.columns
    ]

    comparison = (
        runs.groupby("model")[numeric_columns]
        .mean(numeric_only=True)
    )

    # Sort by log-loss, with missing values last.
    comparison = comparison.sort_values(
        "log_loss",
        ascending=True,
        na_position="last",
    )

    print(
        comparison.round(4).to_string()
    )

    if (
        comparison.empty
        or comparison["log_loss"].notna().sum() == 0
    ):

        print(
            "\nNo valid model comparison could be calculated."
        )

    else:

        winner = comparison["log_loss"].idxmin()

        selected = comparison.loc[winner]

        print(
            f"\nPreferred model by mean test log-loss: {winner}"
        )

        print("\nScreening performance:")

        print(
            f"Mean NPV: {selected['NPV']:.4f}"
        )

        print(
            f"Mean PPV: {selected['PPV']:.4f}"
        )

        print(
            f"Mean ruled-out share: "
            f"{selected['ruled_out_share']:.4f}"
        )

        print(
            f"Mean referred share: "
            f"{selected['referred_share']:.4f}"
        )

        print(
            f"Mean grey share: "
            f"{selected['grey_share']:.4f}"
        )

        print(
            f"Mean diabetic patients wrongly ruled out: "
            f"{selected['diabetic_wrongly_ruled_out']:.2f}"
        )

        if (
            selected["NPV"] >= NPV_TARGET
            and selected["PPV"] >= PPV_TARGET
        ):

            print(
                "\nThe preferred model has the lowest mean "
                "test log-loss and its average NPV and PPV "
                "meet the specified targets."
            )

        else:

            print(
                "\nThe preferred model has the lowest mean "
                "test log-loss, but it does not meet both "
                "average screening targets."
            )

    print(
        "\nClinical limitation: These results are based on "
        "an assignment dataset. External validation, "
        "calibration assessment and prospective clinical "
        "evaluation are necessary before real-world use."
    )

    print("\nAll outputs saved in ./results/")
    print("=" * 65)


if __name__ == "__main__":
    main()
