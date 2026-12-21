import unittest

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS
from src.forecast_diagnostics import count_metrics, score_events
from src.outcomes import bounded_rho, outcome_metrics
from src.probabilities import coherent_score_grid, get_btts, get_over_under


class ForecastDiagnosticsTests(unittest.TestCase):
    def test_batch_score_events_match_served_grid(self):
        goals = np.array([[.61, 1.32], [2.3, 1.75], [7.0, 4.1], [1.1, .98]])
        probabilities = np.array([[.26, .25, .49], [.46, .24, .30], [.72, .1, .18], [.39, .31, .30]])
        actual = np.array([[0, 1], [1, 1], [2, 3], [0, 0]])
        for rho in (-.23, 0., .14):
            with self.subTest(rho=rho):
                over, btts, score = score_events(goals, probabilities, actual, rho)
                for i, ((h, a), probs, (hg, ag)) in enumerate(zip(goals, probabilities, actual)):
                    grid = coherent_score_grid(h, a, probs, bounded_rho(h, a, rho))
                    self.assertAlmostEqual(over[i], get_over_under(grid)[0], places=11)
                    self.assertAlmostEqual(btts[i], get_btts(grid)[0], places=11)
                    self.assertAlmostEqual(score[i], grid[hg, ag], places=11)

    def test_per_target_errors_use_only_observed_counts(self):
        actual = pd.DataFrame([[1, 0, 3, 2, np.nan, 6], [2, 1, 4, 3, 5, 4]], columns=TARGET_COLUMNS)
        predicted = np.array([[.5, .3, 4., 2., 30., 4.], [3., 1., 4., 5., 4.5, 4.]])
        metrics = count_metrics(actual, predicted)
        self.assertEqual(metrics["targets_observed"]["HC"], 1)
        self.assertEqual(metrics["target_mae"]["HC"], .5)
        self.assertEqual(metrics["target_metrics"]["FTHG"]["mean_error"], .25)
        self.assertEqual(metrics["target_metrics"]["AST"]["mean_error"], 1.)

    def test_outcome_event_metrics_include_both_win_classes(self):
        labels = np.array([0, 1, 2, 2])
        probabilities = np.array([[.7, .15, .15], [.2, .6, .2], [.15, .2, .65], [.55, .2, .25]])
        metrics = outcome_metrics(labels, probabilities)["outcomes_by_class"]
        self.assertEqual(metrics["home"]["predicted"], 2)
        self.assertEqual(metrics["away"]["observed"], 2)
        self.assertEqual(metrics["away"]["correct"], 1)
        self.assertAlmostEqual(metrics["draw"]["frequency"], .25)
