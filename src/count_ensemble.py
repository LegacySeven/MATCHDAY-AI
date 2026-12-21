"""Select count-model blends on validation predictions and serve fitted regressors."""

from dataclasses import dataclass

import numpy as np

from src.config import TARGET_COLUMNS


@dataclass
class BlendedCount:
    components: list

    def predict(self, features):
        return sum(weight * model.predict(features[:, indices]).clip(min=.01)
                   for weight, model, indices in self.components)


def select_count_blends(validation, candidates, incumbent):
    """Pick one challenger and a blend weight per target, keeping the incumbent on ties."""
    blends = {}
    for idx, target in enumerate(TARGET_COLUMNS):
        actual = validation[target].to_numpy(dtype=float, na_value=np.nan)
        known = np.isfinite(actual)
        blends[target] = {incumbent: 1.}
        if not known.any():
            continue
        observed = actual[known]
        baseline = candidates[incumbent]["validation_counts"][known, idx]
        best_error = np.abs(observed - baseline).mean()
        for name, candidate in candidates.items():
            if name == incumbent:
                continue
            challenger = candidate["validation_counts"][known, idx]
            for weight in (.25, .5, .75, 1.):
                mixed = (1 - weight) * baseline + weight * challenger
                error = np.abs(observed - mixed).mean()
                if error < best_error - 1e-12:
                    best_error = error
                    blends[target] = {incumbent: 1 - weight, name: weight} if weight < 1 else {name: 1.}
    return blends


def assemble_ensemble(columns, candidates, blends, models):
    index = {column: idx for idx, column in enumerate(columns)}
    return [
        BlendedCount([
            (weight, models[name, target], [index[col] for col in candidates[name]["columns"]])
            for name, weight in weights.items()
        ])
        for target, weights in blends.items()
    ]
