import unittest

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS
from src.count_ensemble import assemble_ensemble, select_count_blends


class FirstColumnModel:
    def predict(self, features):
        return features[:, 0]


class CountEnsembleTests(unittest.TestCase):
    def test_selection_uses_observed_validation_targets_and_keeps_incumbent_on_ties(self):
        validation = pd.DataFrame({target: [1., 3., np.nan] for target in TARGET_COLUMNS})
        validation["AC"] = np.nan
        incumbent = np.full((3, len(TARGET_COLUMNS)), 2.)
        challenger = incumbent.copy()
        challenger[:, 0] = [0., 4., 100.]
        challenger[:, -1] = [0., 4., 100.]
        candidates = {"base": {"validation_counts": incumbent}, "new": {"validation_counts": challenger}}

        blends = select_count_blends(validation, candidates, "base")

        self.assertEqual(blends["FTHG"], {"base": .5, "new": .5})
        self.assertTrue(all(blends[target] == {"base": 1.} for target in TARGET_COLUMNS[1:]))

    def test_prediction_selects_each_source_feature_order(self):
        features = np.array([[8., 2., 3.], [4., 6., 7.]])
        candidates = {"base": {"columns": ["b", "c"]}, "new": {"columns": ["a"]}}
        models = {(name, "FTHG"): FirstColumnModel() for name in candidates}
        blend, = assemble_ensemble(["a", "b", "c"], candidates, {"FTHG": {"base": .75, "new": .25}}, models)

        np.testing.assert_allclose(blend.predict(features), [3.5, 5.5])
