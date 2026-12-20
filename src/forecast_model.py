"""Train and score pre-match count forecasts."""

import json
import logging
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED_DIR, MODEL_DIR, RANDOM_STATE, TARGET_COLUMNS
from src.match_history import VENUE_STATS
from src.probabilities import compute_poisson_grid, get_match_odds

logger = logging.getLogger(__name__)
MODEL_PATH = Path(MODEL_DIR) / "match_forecast.pkl"
REPORT_PATH = Path(DATA_PROCESSED_DIR) / "match_backtest.json"


def original_inputs(columns):
    venue_columns = {
        f"{side}_{stat}_roll5" for side in ("Home", "Away") for stat in VENUE_STATS
    }
    venue_columns.update(("Home_PPG_Home_roll5", "Away_PPG_Away_roll5"))
    return [
        col for col in columns
        if col in venue_columns or col.startswith("H2H_") and col != "H2H_Matches"
        or col.endswith(("_Elo", "_RestDays")) or col in ("Elo_Diff", "Travel_Distance")
    ]


def fit_counts(frame, columns, kind):
    models = []
    X = frame[columns].to_numpy(np.float32)
    for target in TARGET_COLUMNS:
        y = frame[target].to_numpy(dtype=float, na_value=np.nan)
        known = np.isfinite(y)
        if not known.any():
            raise ValueError(f"No training targets for {target}")
        if kind == "Poisson":
            model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=.12, max_iter=200))
        else:
            model = HistGradientBoostingRegressor(
                loss="poisson", max_iter=180, learning_rate=.05, max_leaf_nodes=15,
                min_samples_leaf=65, l2_regularization=4., early_stopping=False,
                random_state=RANDOM_STATE,
            )
        models.append(model.fit(X[known], y[known]))
    return models


def predict_counts(models, features):
    return np.column_stack([model.predict(features) for model in models]).clip(min=.01)


def forecast_metrics(frame, predictions):
    actual = frame[TARGET_COLUMNS].to_numpy(dtype=float, na_value=np.nan)
    per_target = {}
    n_targets = {}
    for idx, target in enumerate(TARGET_COLUMNS):
        observed = np.isfinite(actual[:, idx])
        n_targets[target] = int(observed.sum())
        if observed.any():
            per_target[target] = mean_absolute_error(actual[observed, idx], predictions[observed, idx])
    labels = frame["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    probs = np.array([get_match_odds(compute_poisson_grid(home, away)) for home, away in predictions[:, :2]])
    probs /= probs.sum(axis=1, keepdims=True)
    outcomes = probs.argmax(axis=1)
    return {
        "matches": len(frame), "targets_observed": n_targets, "target_mae": per_target,
        "mean_mae": float(np.mean(list(per_target.values()))),
        "goal_mae": float(np.mean([per_target["FTHG"], per_target["FTAG"]])),
        "outcome_log_loss": log_loss(labels, probs, labels=[0, 1, 2]),
        "outcome_brier": float(np.mean(np.sum((probs - np.eye(3)[labels]) ** 2, axis=1))),
        "outcome_accuracy": accuracy_score(labels, outcomes),
        "outcome_macro_precision": precision_score(labels, outcomes, labels=[0, 1, 2], average="macro", zero_division=0),
        "outcome_precision": dict(zip(("home", "draw", "away"), precision_score(
            labels, outcomes, labels=[0, 1, 2], average=None, zero_division=0
        ).tolist())),
    }


def fit_and_backtest(frame, train, validation, test, team_cols, player_cols, later):
    original = original_inputs(team_cols)
    training = frame.loc[train | validation]
    validation_frame = frame.loc[validation]
    test_frame = frame.loc[test]
    later_frame = frame.loc[later]
    if training.empty or not train.any() or validation_frame.empty or test_frame.empty:
        raise ValueError("Historical train, validation and test splits must all contain matches")
    variants = {
        "Original team inputs": original,
        "Expanded team inputs": team_cols,
    }
    if player_cols and frame.loc[train, ["Home_XI_Known", "Away_XI_Known"]].to_numpy().any():
        variants["Team and predicted XI"] = team_cols + player_cols
    both_xi = (test_frame["Home_XI_Known"] == 1) & (test_frame["Away_XI_Known"] == 1) if player_cols else None
    starting = training[TARGET_COLUMNS].mean().to_numpy()
    report = {
        "fit_matches": int(train.sum()), "validation_matches": int(validation.sum()),
        "test_matches": int(test.sum()), "models": {},
    }
    report["models"]["Historical mean"] = {"test": forecast_metrics(test_frame, np.tile(starting, (len(test_frame), 1)))}
    if not later_frame.empty:
        report["models"]["Historical mean"]["later_test"] = forecast_metrics(
            later_frame, np.tile(starting, (len(later_frame), 1))
        )
    champion = None
    best_validation = np.inf
    player_model = None
    best_player_validation = np.inf
    for name, columns in variants.items():
        for kind in ("Poisson", "Boosted Poisson"):
            label = f"{name} / {kind}"
            logger.info("Training %s", label)
            fitted = fit_counts(frame.loc[train], columns, kind)
            scores = forecast_metrics(validation_frame, predict_counts(fitted, validation_frame[columns].to_numpy(np.float32)))
            fitted = fit_counts(training, columns, kind)
            predictions = predict_counts(fitted, test_frame[columns].to_numpy(np.float32))
            metrics = {"validation": scores, "test": forecast_metrics(test_frame, predictions)}
            if both_xi is not None and both_xi.any():
                metrics["test_both_xi"] = forecast_metrics(test_frame.loc[both_xi], predictions[both_xi.to_numpy()])
            if not later_frame.empty:
                metrics["later_test"] = forecast_metrics(
                    later_frame, predict_counts(fitted, later_frame[columns].to_numpy(np.float32))
                )
            report["models"][label] = metrics
            logger.info("%s | validation MAE %.4f | test MAE %.4f | test 1X2 log loss %.4f",
                        label, scores["mean_mae"], metrics["test"]["mean_mae"], metrics["test"]["outcome_log_loss"])
            candidate = {"name": label, "columns": columns, "models": fitted}
            if scores["mean_mae"] < best_validation:
                best_validation = scores["mean_mae"]
                champion = candidate
            if name == "Team and predicted XI" and scores["mean_mae"] < best_player_validation:
                best_player_validation = scores["mean_mae"]
                player_model = candidate
    champion = {**champion, "player_model": player_model}
    report["selected_model"] = champion["name"]
    return champion, report


def save_forecast(bundle, report):
    for path, payload in ((MODEL_PATH, pickle.dumps(bundle)), (REPORT_PATH, json.dumps(report, indent=2).encode())):
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            output.write(payload)
        try:
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_forecast():
    with MODEL_PATH.open("rb") as handle:
        return pickle.load(handle)
