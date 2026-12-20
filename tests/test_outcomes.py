import unittest

import numpy as np

from src.outcomes import bounded_rho, choose_draw_ratio, fit_draw_correction, outcome_metrics, outcome_picks, poisson_probabilities
from src.probabilities import coherent_score_grid, get_btts, get_match_odds, get_over_under


class OutcomeTests(unittest.TestCase):
    def test_low_score_adjustment_preserves_total_and_adds_draw_mass(self):
        goals = np.array([[1.3, 1.1], [4.0, 3.5]])
        independent = poisson_probabilities(goals)
        adjusted = poisson_probabilities(goals, rho=-.12)
        self.assertTrue(np.all(adjusted[:, 1] > independent[:, 1]))
        np.testing.assert_allclose(adjusted.sum(axis=1), 1.)
        self.assertTrue((adjusted > 0).all())

    def test_draw_correction_is_fit_on_observed_low_scores(self):
        goals = np.tile([1.2, 1.2], (60, 1))
        results = np.repeat([[0, 0], [1, 1], [1, 0], [0, 1]], [18, 22, 10, 10], axis=0)
        self.assertLess(fit_draw_correction(goals, results), 0.)

    def test_picks_can_favor_draw_without_changing_probabilities(self):
        labels = [0, 2, 1, 1, 0, 2]
        probs = np.array([[.6, .25, .15], [.15, .25, .6], [.42, .36, .22],
                          [.22, .36, .42], [.49, .27, .24], [.24, .27, .49]])
        threshold = choose_draw_ratio(labels, probs)
        np.testing.assert_array_equal(outcome_picks(probs, threshold), labels)
        original = outcome_metrics(labels, probs)
        adjusted = outcome_metrics(labels, probs, threshold)
        self.assertEqual(adjusted["draw"]["correct"], 2)
        self.assertEqual(adjusted["outcome_log_loss"], original["outcome_log_loss"])

    def test_calibrated_score_grid_matches_all_probability_views(self):
        home, away = 7.0, 4.1
        expected = [0.68, 0.20, 0.12]
        grid = coherent_score_grid(home, away, expected, bounded_rho(home, away, -.4))
        self.assertTrue((grid >= 0).all())
        np.testing.assert_allclose(get_match_odds(grid), expected, atol=1e-12)
        self.assertAlmostEqual(sum(get_over_under(grid)), 1.)
        self.assertAlmostEqual(sum(get_btts(grid)), 1.)


if __name__ == "__main__":
    unittest.main()
