"""Estimate and backtest home/draw/away probabilities and outcome picks."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import skellam
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import HOME_ADVANTAGE

OUTCOMES = ("home", "draw", "away")
METHODS = ("Independent Poisson", "Dixon-Coles", "Direct multinomial", "Dixon-Coles and multinomial blend")


def outcome_labels(frame):
    return frame["FTR"].map({"H": 0, "D": 1, "A": 2}).to_numpy(dtype=int)


def bounded_rho(home, away, rho):
    lower = -.99 / np.maximum(home, away)
    upper = np.minimum(.99, .99 / (home * away))
    return np.clip(rho, lower, upper)


def poisson_probabilities(goals, rho=0.):
    home, away = np.asarray(goals, dtype=float)[:, :2].T.clip(min=.01)
    adjustment = bounded_rho(home, away, rho) * home * away * np.exp(-home - away)
    probabilities = np.column_stack((
        skellam.sf(0, home, away) + adjustment,
        skellam.pmf(0, home, away) - 2 * adjustment,
        skellam.cdf(-1, home, away) + adjustment,
    )).clip(min=1e-12)
    return probabilities / probabilities.sum(axis=1, keepdims=True)


def fit_draw_correction(goals, scores):
    """Fit the four-cell Dixon-Coles correction on forecasts made out of sample."""
    low = np.asarray(scores).max(axis=1) <= 1
    if not low.any():
        return 0.
    home, away = np.asarray(goals)[low, :2].T.clip(min=.01)
    actual_home, actual_away = np.asarray(scores)[low].T
    # The independent Poisson term in the joint likelihood is constant in rho.
    coefficients = np.select(
        [(actual_home == 0) & (actual_away == 0), actual_home == 0, actual_away == 0],
        [-home * away, home, away],
        default=-1.,
    )
    result = minimize_scalar(
        lambda rho: -np.log1p(coefficients * bounded_rho(home, away, rho)).sum(),
        bounds=(-.4, .35), method="bounded",
    )
    return float(result.x)


def direct_inputs(X, columns):
    """Include explicitly symmetric indicators of a close matchup."""
    index = {column: idx for idx, column in enumerate(columns)}
    balanced_elo = np.abs(X[:, index["Elo_Diff"]] + HOME_ADVANTAGE)
    if "Pre_HomeGoalStrength" in index:
        goal_difference = np.abs(X[:, index["Pre_HomeGoalStrength"]] - X[:, index["Pre_AwayGoalStrength"]])
    else:
        goal_difference = np.abs(
            X[:, index["Home_GF_roll5"]] + X[:, index["Away_GA_roll5"]]
            - X[:, index["Away_GF_roll5"]] - X[:, index["Home_GA_roll5"]]
        )
    return np.column_stack((X, balanced_elo, goal_difference))


def fit_direct(frame, columns):
    X = direct_inputs(frame[columns].to_numpy(np.float32), columns)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.035, max_iter=150))
    return model.fit(X, outcome_labels(frame))


def outcome_picks(probabilities, draw_ratio=1.):
    probabilities = np.asarray(probabilities)
    if draw_ratio == 1.:
        return probabilities.argmax(axis=1)
    decisive = np.argmax(probabilities[:, (0, 2)], axis=1) * 2
    strongest_win = probabilities[np.arange(len(probabilities)), decisive]
    return np.where(probabilities[:, 1] >= draw_ratio * strongest_win, 1, decisive)


def choose_draw_ratio(labels, probabilities):
    """Improve validation macro F1 within one accuracy percentage point of argmax."""
    base = probabilities.argmax(axis=1)
    min_accuracy = accuracy_score(labels, base) - .01
    best_f1 = f1_score(labels, base, labels=[0, 1, 2], average="macro", zero_division=0)
    best_ratio = 1.
    for ratio in np.arange(.98, .59, -.02):
        picked = outcome_picks(probabilities, ratio)
        if accuracy_score(labels, picked) < min_accuracy:
            continue
        macro_f1 = f1_score(labels, picked, labels=[0, 1, 2], average="macro", zero_division=0)
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_ratio = round(float(ratio), 2)
    return best_ratio


@dataclass
class OutcomeModel:
    method: str
    rho: float = 0.
    classifier: object = None
    draw_ratio: float = 1.

    @property
    def score_rho(self):
        return self.rho if self.method in (METHODS[1], METHODS[3]) else 0.

    def probabilities(self, counts, X, columns):
        if self.method == METHODS[0]:
            return poisson_probabilities(counts)
        if self.method == METHODS[1]:
            return poisson_probabilities(counts, self.rho)
        direct = self.classifier.predict_proba(direct_inputs(X, columns))
        if self.method == METHODS[2]:
            return direct
        return (poisson_probabilities(counts, self.rho) + direct) / 2.


def outcome_metrics(labels, probabilities, draw_ratio=1.):
    labels = np.asarray(labels)
    picks = outcome_picks(probabilities, draw_ratio)
    precision, recall, f1, counts = precision_recall_fscore_support(
        labels, picks, labels=[0, 1, 2], zero_division=0
    )
    errors = probabilities - np.eye(3)[labels]
    by_class = {}
    for idx, name in enumerate(OUTCOMES):
        actual = labels == idx
        by_class[name] = {
            "average_precision": average_precision_score(actual, probabilities[:, idx]) if counts[idx] else None,
            "brier": float(np.mean(errors[:, idx] ** 2)),
            "mean_probability": float(probabilities[:, idx].mean()),
            "frequency": float(actual.mean()),
            "correct": int(np.sum(actual & (picks == idx))),
            "predicted": int(np.sum(picks == idx)),
            "observed": int(counts[idx]),
        }
    return {
        "outcome_log_loss": log_loss(labels, probabilities, labels=[0, 1, 2]),
        "outcome_brier": float(np.mean(np.sum(errors ** 2, axis=1))),
        "outcome_rps": float(np.mean(np.cumsum(errors, axis=1)[:, :2] ** 2)),
        "outcome_accuracy": accuracy_score(labels, picks),
        "outcome_argmax_accuracy": accuracy_score(labels, probabilities.argmax(axis=1)),
        "outcome_macro_precision": float(precision.mean()),
        "outcome_macro_recall": float(recall.mean()),
        "outcome_macro_f1": float(f1.mean()),
        "outcome_precision": dict(zip(OUTCOMES, precision.tolist())),
        "outcome_recall": dict(zip(OUTCOMES, recall.tolist())),
        "outcomes_by_class": by_class,
        "draw": by_class["draw"],
    }
