"""Evaluate count forecasts and events from the calibrated score distribution."""

import numpy as np
from scipy.stats import poisson
from sklearn.metrics import mean_absolute_error, mean_poisson_deviance

from src.config import TARGET_COLUMNS
from src.outcomes import bounded_rho, outcome_labels, outcome_metrics, poisson_probabilities


def count_metrics(frame, predictions):
    actual = frame[TARGET_COLUMNS].to_numpy(dtype=float, na_value=np.nan)
    targets = {}
    n_targets = {}
    for idx, target in enumerate(TARGET_COLUMNS):
        observed = np.isfinite(actual[:, idx])
        n_targets[target] = int(observed.sum())
        if observed.any():
            y, guess = actual[observed, idx], predictions[observed, idx]
            error = guess - y
            targets[target] = {
                "mae": mean_absolute_error(y, guess),
                "rmse": float(np.mean(error ** 2) ** .5),
                "mean_error": float(error.mean()),
                "poisson_deviance": mean_poisson_deviance(y, guess),
            }
    per_target = {name: metrics["mae"] for name, metrics in targets.items()}
    return {
        "matches": len(frame), "targets_observed": n_targets, "target_mae": per_target, "target_metrics": targets,
        "mean_mae": float(np.mean(list(per_target.values()))),
        "goal_mae": (per_target["FTHG"] + per_target["FTAG"]) / 2,
    }


def forecast_metrics(frame, predictions):
    return {
        **count_metrics(frame, predictions),
        **outcome_metrics(outcome_labels(frame), poisson_probabilities(predictions)),
    }


def score_events(goals, probabilities, actual_scores, rho=0.):
    """Compute exact score-event mass under the same reweighting used by the serving grid."""
    home, away = goals[:, :2].T.clip(min=.01)
    hm = poisson.pmf(np.arange(3), home[:, None])
    aw = poisson.pmf(np.arange(3), away[:, None])
    q = bounded_rho(home, away, rho) * hm[:, 1] * aw[:, 1]
    weights = probabilities / poisson_probabilities(goals, rho)
    under = np.column_stack((
        (hm[:, 1] + hm[:, 2]) * aw[:, 0] + q,
        hm[:, 0] * aw[:, 0] + hm[:, 1] * aw[:, 1] - 2 * q,
        hm[:, 0] * (aw[:, 1] + aw[:, 2]) + q,
    ))
    neither_or_only_one = np.column_stack((
        (1 - hm[:, 0]) * aw[:, 0] + q,
        hm[:, 0] * aw[:, 0] - q,
        hm[:, 0] * (1 - aw[:, 0]) + q,
    ))
    h, a = np.asarray(actual_scores).T
    low_score = np.select(
        [(h == 0) & (a == 0), (h == 1) & (a == 0), (h == 0) & (a == 1), (h == 1) & (a == 1)],
        [-q, q, q, -q],
    )
    classes = np.select([h > a, h == a], [0, 1], default=2)
    observed_score = (poisson.pmf(h, home) * poisson.pmf(a, away) + low_score) * weights[np.arange(len(h)), classes]
    return (
        1 - np.sum(under * weights, axis=1),
        1 - np.sum(neither_or_only_one * weights, axis=1),
        observed_score,
    )


def binary_event_metrics(observed, probability):
    clipped = np.clip(probability, 1e-12, 1 - 1e-12)
    return {
        "log_loss": float(-np.mean(np.where(observed, np.log(clipped), np.log1p(-clipped)))),
        "brier": float(np.mean((clipped - observed) ** 2)),
        "accuracy": float(np.mean((clipped >= .5) == observed)),
        "mean_probability": float(clipped.mean()),
        "observed_rate": float(observed.mean()),
    }


def goal_distribution_metrics(frame, counts, probabilities, rho):
    actual = frame[TARGET_COLUMNS[:2]].to_numpy(dtype=int)
    over, btts, score = score_events(counts, probabilities, actual, rho)
    return {
        "scoreline_log_loss": float(-np.log(score.clip(min=1e-12)).mean()),
        "over_2_5": binary_event_metrics(actual.sum(axis=1) >= 3, over),
        "both_teams_score": binary_event_metrics((actual > 0).all(axis=1), btts),
    }
