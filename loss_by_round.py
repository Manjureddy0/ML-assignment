"""My own addition: log-loss as the models grow, which neither tool's script drew.

Uses the settings Claude's script chose on the 81/19 split with seed 0. Validation rows are taken from the
training rows, so the test set is not used.

Run from the repository folder, after claude_screen/screen.py:
    python loss_by_round.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "claude_screen" / "results"
FEATURES = ["pregnancies", "glucose", "blood_pressure", "skin_thickness", "insulin", "bmi", "pedigree", "age"]
ROUNDS = 400
TREES = list(range(25, 501, 25))


def chosen_settings(model):
    """The settings recorded for one model on the 81/19 split, seed 0."""
    runs = pd.read_csv(RESULTS / "runs.csv")
    row = runs[(runs.split == "81/19") & (runs.seed == 0) & (runs.model == model)].iloc[0]
    values = dict(part.split("=") for part in row.settings.split("; "))
    return {key: float(value) if "." in value else int(value) for key, value in values.items()}


def fill_by_age_band(train, other):
    """Median of the age band, learnt from the training rows (the forest only)."""
    bands = lambda frame: pd.cut(frame.age.fillna(train.age.median()), [0, 30, 40, 50, 60, 200], labels=False)
    medians = train.groupby(bands(train)).median()
    def apply(frame):
        fill = medians.reindex(bands(frame)).set_index(frame.index)
        return frame.fillna(fill).fillna(train.median())
    return apply(train), apply(other)


def main():
    data = pd.read_csv(RESULTS / "clean.csv")
    x, y = data[FEATURES], data["outcome"].to_numpy()
    train, _ = train_test_split(np.arange(len(data)), test_size=0.19, stratify=y, random_state=0)
    fit, check = train_test_split(train, test_size=0.25, stratify=y[train], random_state=0)

    settings = chosen_settings("XGBoost")
    used = settings.pop("n_rounds")
    booster = xgb.XGBClassifier(n_estimators=ROUNDS, objective="binary:logistic", eval_metric="logloss",
                                tree_method="hist", random_state=0, n_jobs=1, **settings)
    booster.fit(x.iloc[fit], y[fit], eval_set=[(x.iloc[fit], y[fit]), (x.iloc[check], y[check])], verbose=False)
    history = booster.evals_result()

    forest_settings = chosen_settings("Random Forest")
    fit_x, check_x = fill_by_age_band(x.iloc[fit], x.iloc[check])
    train_loss, check_loss = [], []
    forest = RandomForestClassifier(warm_start=True, random_state=0, n_jobs=-1, **forest_settings)
    for trees in TREES:
        forest.set_params(n_estimators=trees)
        forest.fit(fit_x, y[fit])
        train_loss.append(log_loss(y[fit], forest.predict_proba(fit_x)[:, 1]))
        check_loss.append(log_loss(y[check], forest.predict_proba(check_x)[:, 1]))

    figure, (left, right) = plt.subplots(1, 2, figsize=(6.4, 2.5), dpi=300)
    steps = np.arange(1, ROUNDS + 1)
    left.plot(steps, history["validation_0"]["logloss"], "--", color="#1b6f6a", label="training rows")
    left.plot(steps, history["validation_1"]["logloss"], color="#c2571a", label="validation rows")
    left.axvline(used, color="grey", lw=0.8, ls=":", label=f"rounds used ({used})")
    left.set(title="XGBoost", xlabel="boosting round", ylabel="log-loss")
    right.plot(TREES, train_loss, "--", color="#1b6f6a", label="training rows")
    right.plot(TREES, check_loss, color="#c2571a", label="validation rows")
    right.set(title="Random Forest", xlabel="number of trees")
    for axis in (left, right):
        axis.tick_params(labelsize=7)
        axis.legend(fontsize=6.5, frameon=False)
        axis.title.set_fontsize(9)
        axis.xaxis.label.set_fontsize(8)
        axis.yaxis.label.set_fontsize(8)
    figure.tight_layout()
    figure.savefig(RESULTS / "loss_by_round.png")

    best = int(np.argmin(history["validation_1"]["logloss"])) + 1
    print(f"XGBoost: {used} rounds used; validation log-loss lowest at round {best} "
          f"({min(history['validation_1']['logloss']):.3f}), {history['validation_1']['logloss'][-1]:.3f} at {ROUNDS}")
    print(f"Forest: validation log-loss {check_loss[3]:.3f} at {TREES[3]} trees, {check_loss[-1]:.3f} at {TREES[-1]}")


if __name__ == "__main__":
    main()
