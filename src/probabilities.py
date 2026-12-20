import math
from typing import Tuple, List

import numpy as np
from scipy.stats import poisson

def poisson_prob(lam: float, k: int) -> float:
    """Calculates the Poisson probability of exactly k events given a rate of lam."""
    # Handle negative lambdas gracefully just in case model predicts slightly negative
    lam = max(0.01, lam)
    return (math.pow(lam, k) * math.exp(-lam)) / math.factorial(k)

def compute_poisson_grid(home_lambda: float, away_lambda: float, max_goals: int = 10) -> List[List[float]]:
    """
    Computes a 2D grid of probabilities for scorelines from 0-0 up to max_goals-max_goals.
    grid[h][a] gives the probability of Home scoring h goals and Away scoring a goals.
    """
    home = [poisson_prob(home_lambda, score) for score in range(max_goals + 1)]
    away = [poisson_prob(away_lambda, score) for score in range(max_goals + 1)]
    return [[home_prob * away_prob for away_prob in away] for home_prob in home]

def get_match_odds(grid: List[List[float]]) -> Tuple[float, float, float]:
    """Returns probabilities for (Home Win, Draw, Away Win)."""
    hw, d, aw = 0.0, 0.0, 0.0
    for h in range(len(grid)):
        for a in range(len(grid[h])):
            prob = grid[h][a]
            if h > a:
                hw += prob
            elif h == a:
                d += prob
            else:
                aw += prob
    return hw, d, aw

def get_over_under(grid: List[List[float]], threshold: float = 2.5) -> Tuple[float, float]:
    """Returns probabilities for (Over, Under) a specific goals threshold."""
    over, under = 0.0, 0.0
    for h in range(len(grid)):
        for a in range(len(grid[h])):
            prob = grid[h][a]
            if h + a > threshold:
                over += prob
            else:
                under += prob
    return over, under

def get_btts(grid: List[List[float]]) -> Tuple[float, float]:
    """Returns probabilities for Both Teams to Score (Yes, No)."""
    btts_yes, btts_no = 0.0, 0.0
    for h in range(len(grid)):
        for a in range(len(grid[h])):
            prob = grid[h][a]
            if h > 0 and a > 0:
                btts_yes += prob
            else:
                btts_no += prob
    return btts_yes, btts_no


def coherent_score_grid(home, away, outcome_probabilities, rho=0.):
    """Preserve relative score probabilities within each calibrated outcome."""
    rates = np.asarray([home, away], dtype=float).clip(min=.01)
    largest = float(rates.max())
    limit = max(10, math.ceil(largest + 8 * math.sqrt(largest) + 6))
    scores = np.arange(limit + 1)
    grid = np.outer(poisson.pmf(scores, rates[0]), poisson.pmf(scores, rates[1]))
    delta = rho * grid[1, 1]
    grid[:2, :2] += np.array([[-delta, delta], [delta, -delta]])
    difference = scores[:, None] - scores
    for target, mask in zip(outcome_probabilities, (difference > 0, difference == 0, difference < 0)):
        grid[mask] *= target / grid[mask].sum()
    return grid
