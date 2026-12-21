"""Train and score pre-match count forecasts."""

import json
import logging
import pickle
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED_DIR, MODEL_DIR, RANDOM_STATE, TARGET_COLUMNS
from src.count_ensemble import assemble_ensemble, select_count_blends
from src.forecast_diagnostics import forecast_metrics, goal_distribution_metrics
from src.match_history import VENUE_STATS
from src.outcomes import (
    METHODS, OutcomeModel, choose_draw_ratio, fit_direct, fit_draw_correction,
    outcome_labels, outcome_metrics, poisson_probabilities,
)

logger = logging.getLogger(__name__)
MODEL_PATH = Path(MODEL_DIR) / "match_forecast.pkl"
REPORT_PATH = Path(DATA_PROCESSED_DIR) / "match_backtest.json"
RECENT_POISSON = "Recency-weighted Poisson"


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


def fit_counts(frame, columns, kind, targets=TARGET_COLUMNS):
    models = []
    X = frame[columns].to_numpy(np.float32)
    weights = None
    if kind == RECENT_POISSON:
        ages = (frame["Date"].max() - frame["Date"]).dt.days.to_numpy()
        weights = np.exp2(-ages / (3 * 365.25))
    for target in targets:
        y = frame[target].to_numpy(dtype=float, na_value=np.nan)
        known = np.isfinite(y)
        if not known.any():
            raise ValueError(f"No training targets for {target}")
        if kind in ("Poisson", RECENT_POISSON):
            model = make_pipeline(StandardScaler(), PoissonRegressor(alpha=.12, max_iter=200))
        else:
            model = HistGradientBoostingRegressor(
                loss="poisson", max_iter=180, learning_rate=.05, max_leaf_nodes=15,
                min_samples_leaf=65, l2_regularization=4., early_stopping=False,
                random_state=RANDOM_STATE,
            )
        fit_args = {"poissonregressor__sample_weight": weights[known]} if weights is not None else {}
        models.append(model.fit(X[known], y[known], **fit_args))
    return models


def predict_counts(models, features):
    return np.column_stack([model.predict(features) for model in models]).clip(min=.01)


def backtest_outcomes(candidate, train_frame, validation_frame, test_frames, *, refit_goals=None):
    columns = candidate["columns"]
    validation_counts = candidate["validation_counts"]
    logger.info("Calibrating outcome probabilities for %s", candidate["name"])
    validation_X = validation_frame[columns].to_numpy(np.float32)
    validation_labels = outcome_labels(validation_frame)
    calibration_season = train_frame.iloc[-1]["Season"]
    calibration = train_frame.loc[train_frame["Season"] == calibration_season]
    earlier = train_frame.loc[train_frame["Date"] < calibration["Date"].min()]
    score_cols = TARGET_COLUMNS[:2]
    calibration_regressors = (fit_counts(earlier, columns, candidate["kind"], targets=score_cols)
                                if refit_goals is None else refit_goals(earlier))
    calibration_counts = predict_counts(calibration_regressors, calibration[columns].to_numpy(np.float32))
    calibration_scores = calibration[score_cols].to_numpy()
    rho = fit_draw_correction(calibration_counts, calibration_scores)
    direct = fit_direct(train_frame, columns)
    candidates = {}
    for method in METHODS:
        model = OutcomeModel(method, rho, direct)
        probs = model.probabilities(validation_counts, validation_X, columns)
        candidates[method] = {
            **outcome_metrics(validation_labels, probs),
            "goal_distributions": goal_distribution_metrics(validation_frame, validation_counts, probs, model.score_rho),
        }
    selected = min(candidates, key=lambda method: candidates[method]["outcome_log_loss"])
    validation_model = OutcomeModel(selected, rho, direct)
    validation_probabilities = validation_model.probabilities(validation_counts, validation_X, columns)
    draw_ratio = choose_draw_ratio(validation_labels, validation_probabilities)
    calibrated = OutcomeModel(
        selected,
        fit_draw_correction(
            np.concatenate((calibration_counts, validation_counts[:, :2])),
            np.concatenate((calibration_scores, validation_frame[score_cols].to_numpy())),
        ) if selected in (METHODS[1], METHODS[3]) else 0.,
        fit_direct(pd.concat([train_frame, validation_frame]), columns) if selected in METHODS[2:] else None,
        draw_ratio,
    )
    candidate["outcome"] = calibrated
    report = {
        "selected_method": selected,
        "rho": calibrated.rho,
        "draw_pick_ratio": draw_ratio,
        "validation_candidates": candidates,
        "validation_policy": outcome_metrics(validation_labels, validation_probabilities, draw_ratio),
    }
    for split, held_out in test_frames.items():
        if held_out.empty:
            continue
        X = held_out[columns].to_numpy(np.float32)
        labels = outcome_labels(held_out)
        counts = predict_counts(candidate["models"], X)
        probabilities = calibrated.probabilities(counts, X, columns)
        independent = poisson_probabilities(counts)
        report[split] = {
            "independent_poisson": outcome_metrics(labels, independent),
            "calibrated_argmax": outcome_metrics(labels, probabilities),
            "calibrated_pick": outcome_metrics(labels, probabilities, draw_ratio),
            "goal_distributions": {
                "independent_poisson": goal_distribution_metrics(held_out, counts, independent, 0.),
                "calibrated": goal_distribution_metrics(held_out, counts, probabilities, calibrated.score_rho),
            },
        }
    return report


def fit_candidate(name, columns, kind, train_frame, validation_frame, training, evaluation_frames):
    label = f"{name} / {kind}"
    logger.info("Training %s", label)
    fitted = fit_counts(train_frame, columns, kind)
    validation_counts = predict_counts(fitted, validation_frame[columns].to_numpy(np.float32))
    scores = forecast_metrics(validation_frame, validation_counts)
    fitted = fit_counts(training, columns, kind)
    metrics = {"validation": scores}
    for split, held_out in evaluation_frames.items():
        predictions = predict_counts(fitted, held_out[columns].to_numpy(np.float32))
        metrics[split] = forecast_metrics(held_out, predictions)
    logger.info("%s | validation MAE %.4f | test MAE %.4f | test 1X2 log loss %.4f",
                label, scores["mean_mae"], metrics["test"]["mean_mae"], metrics["test"]["outcome_log_loss"])
    return {"name": label, "columns": columns, "models": fitted, "kind": kind,
            "validation_counts": validation_counts}, metrics


def backtest_count_ensemble(incumbent, candidates, train, validation, evaluation_frames, test_frames):
    blends = select_count_blends(validation, candidates, incumbent)
    sources = dict.fromkeys(name for weights in blends.values() for name in weights)
    columns = list(dict.fromkeys(col for name in sources for col in candidates[name]["columns"]))
    fitted = {
        (name, target): candidates[name]["models"][idx]
        for idx, (target, weights) in enumerate(blends.items()) for name in weights
    }
    validation_counts = np.column_stack([
        sum(weight * candidates[name]["validation_counts"][:, idx] for name, weight in weights.items())
        for idx, weights in enumerate(blends.values())
    ])
    models = assemble_ensemble(columns, candidates, blends, fitted)
    ensemble = {"name": "Target-specific count ensemble", "columns": columns,
                "models": models, "validation_counts": validation_counts}
    metrics = {"validation": forecast_metrics(validation, validation_counts)}
    for split, held_out in evaluation_frames.items():
        predictions = predict_counts(models, held_out[columns].to_numpy(np.float32))
        metrics[split] = forecast_metrics(held_out, predictions)

    def refit_goals(earlier):
        goal_blends = {target: blends[target] for target in TARGET_COLUMNS[:2]}
        earlier_models = {}
        for target, weights in goal_blends.items():
            for name in weights:
                source = candidates[name]
                earlier_models[name, target] = fit_counts(earlier, source["columns"], source["kind"], (target,))[0]
        return assemble_ensemble(columns, candidates, goal_blends, earlier_models)

    outcomes = backtest_outcomes(ensemble, train, validation, test_frames, refit_goals=refit_goals)
    return ensemble, metrics, {"incumbent": incumbent, "weights_by_target": blends, "outcomes": outcomes}


def fit_and_backtest(frame, train, validation, test, team_cols, player_cols, later, *,
                     fast=False, production_sets=None, repeat_groups=None, latest=None, target_ensemble=False):
    original = original_inputs(team_cols)
    training = frame.loc[train | validation]
    train_frame = frame.loc[train]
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
    production_sets = production_sets or {}
    variants.update(production_sets)
    xg_history = test_frame.get("Pre_XGCoverage")
    both_xi = (test_frame["Home_XI_Known"] == 1) & (test_frame["Away_XI_Known"] == 1) if player_cols else None
    test_frames = {"test": test_frame}
    if not later_frame.empty:
        test_frames["later_test"] = later_frame
    if latest is not None and latest.any():
        test_frames["latest_test"] = frame.loc[latest]
    evaluation_frames = test_frames.copy()
    if both_xi is not None and both_xi.any():
        evaluation_frames["test_both_xi"] = test_frame.loc[both_xi]
    if xg_history is not None:
        for cohort, mask in (("with_xg_history", xg_history.gt(0)), ("without_xg_history", xg_history.eq(0))):
            if mask.any():
                evaluation_frames[cohort] = test_frame.loc[mask]
    starting = training[TARGET_COLUMNS].mean().to_numpy()
    report = {
        "fit_matches": int(train.sum()), "validation_matches": int(validation.sum()),
        "test_matches": int(test.sum()), "models": {},
    }
    report["models"]["Historical mean"] = {
        split: forecast_metrics(held_out, np.tile(starting, (len(held_out), 1)))
        for split, held_out in test_frames.items()
    }
    champion = None
    best_validation = np.inf
    player_model = None
    best_player_validation = np.inf
    production_model = None
    best_production_validation = np.inf
    candidates = {}
    for name, columns in variants.items():
        for kind in (("Poisson",) if fast else ("Poisson", "Boosted Poisson")):
            candidate, metrics = fit_candidate(
                name, columns, kind, train_frame, validation_frame, training, evaluation_frames,
            )
            report["models"][candidate["name"]] = metrics
            if target_ensemble:
                candidates[candidate["name"]] = candidate
            scores = metrics["validation"]
            if name not in production_sets and scores["mean_mae"] < best_validation:
                best_validation = scores["mean_mae"]
                champion = candidate
            if name == "Team and predicted XI" and scores["mean_mae"] < best_player_validation:
                best_player_validation = scores["mean_mae"]
                player_model = candidate
            if name in production_sets and scores["outcome_log_loss"] < best_production_validation:
                best_production_validation = scores["outcome_log_loss"]
                production_model = candidate
    champion_kind = champion["kind"]
    report["outcomes"] = backtest_outcomes(champion, train_frame, validation_frame, test_frames)
    if player_model is not None and player_model is not champion:
        report["player_model_outcomes"] = backtest_outcomes(player_model, frame.loc[train], validation_frame, test_frames)
    if production_model is not None:
        report["production_model"] = production_model["name"]
        report["production_outcomes"] = backtest_outcomes(
            production_model, frame.loc[train], validation_frame, test_frames
        )
    augmented_model = None
    if repeat_groups:
        logger.info("Repeating the fit with additional feature groups on %s", champion["name"])
        report["augmentation_outcomes"] = {}
        best_loss = np.inf
        for name, additions in repeat_groups.items():
            columns = list(dict.fromkeys([*champion["columns"], *additions]))
            if columns == champion["columns"]:
                continue
            candidate, metrics = fit_candidate(
                name, columns, champion_kind, train_frame, validation_frame, training, evaluation_frames,
            )
            label = candidate["name"]
            report["models"][label] = metrics
            if target_ensemble:
                candidates[label] = candidate
            outcomes = backtest_outcomes(candidate, train_frame, validation_frame, test_frames)
            report["augmentation_outcomes"][label] = outcomes
            loss = outcomes["validation_policy"]["outcome_log_loss"]
            if loss < best_loss:
                augmented_model, best_loss = candidate, loss
        if augmented_model is not None:
            report["augmented_model"] = augmented_model["name"]
    ensemble = None
    if target_ensemble:
        candidate, metrics = fit_candidate(
            "Selected inputs", champion["columns"], RECENT_POISSON,
            train_frame, validation_frame, training, evaluation_frames,
        )
        report["models"][candidate["name"]] = metrics
        candidates[candidate["name"]] = candidate
        ensemble, metrics, details = backtest_count_ensemble(
            champion["name"], candidates, train_frame, validation_frame, evaluation_frames, test_frames,
        )
        report["target_ensemble"] = details
        report["models"][ensemble["name"]] = metrics
    for model in (champion, player_model, production_model, augmented_model, ensemble):
        if model is not None:
            model.pop("kind", None)
            model.pop("validation_counts", None)
    champion = {**champion, "player_model": player_model, "production_model": production_model,
                "augmented_model": augmented_model, "target_ensemble": ensemble}
    report["selected_model"] = champion["name"]
    report["count_models_by_target"] = {
        target: min(
            (name for name, metrics in report["models"].items()
             if (ensemble is None or name != ensemble["name"])
             and target in metrics.get("validation", {}).get("target_mae", {})),
            key=lambda name: report["models"][name]["validation"]["target_mae"][target],
            default=None,
        )
        for target in TARGET_COLUMNS
    }
    return champion, report


def save_forecast(bundle, report, *, model_path=MODEL_PATH, report_path=REPORT_PATH):
    for path, payload in ((model_path, pickle.dumps(bundle)), (report_path, json.dumps(report, indent=2).encode())):
        path.parent.mkdir(exist_ok=True, parents=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temp = Path(output.name)
            output.write(payload)
        try:
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_forecast(path=MODEL_PATH):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)
