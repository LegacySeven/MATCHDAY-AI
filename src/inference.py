"""Forecast fixtures using exactly the same feature logic as training."""

from typing import Optional

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS, TARGET_LABELS
from src.forecast_model import MODEL_PATH, load_forecast, predict_counts
from src.lineup import day_number, lineup_features, load_availability, predict_side
from src.match_history import fixture_day, replay_history
from src.outcomes import METHODS, OUTCOMES, OutcomeModel, bounded_rho, outcome_picks
from src.probabilities import coherent_score_grid, get_btts, get_over_under

class MatchPredictor:
    def __init__(self, df, feature_cols, model, model_name="Best", *, archive=None, ranker=None,
                 outcome=None, trained_through=None, production=None):
        self.df = df
        self.feature_cols = feature_cols
        self.model = model
        self.model_name = model_name
        self.archive = archive
        self.ranker = ranker
        self.outcome = outcome or OutcomeModel(METHODS[0])
        self.trained_through = trained_through
        self.production = production
        self.last_day = df["Date"].max()
        self.current = replay_history(df, self.last_day + pd.Timedelta(days=1), production=production)

    def _resolve_league(self, home, away):
        matches = self.df.loc[
            self.df["HomeTeam"].isin([home, away]) | self.df["AwayTeam"].isin([home, away])
        ]
        for league in matches.sort_values("Date", ascending=False)["League"].unique():
            known = self.get_known_teams(league)
            if home in known and away in known:
                return league
        return ""

    def forecast(self, home_team, away_team, league="", date=None, *, available=None):
        if home_team == away_team:
            raise ValueError("Home and away teams must differ")
        day = fixture_day(pd.Timestamp.now() if date is None else date)
        league = league or self._resolve_league(home_team, away_team)
        if not league:
            raise ValueError("Select two known teams from the same supported league")
        known_teams = self.get_known_teams(league)
        unknown = [name for name in (home_team, away_team) if name not in known_teams]
        if unknown:
            raise ValueError(f"Unknown team in {league}: {', '.join(unknown)}. Use the team name from the dataset.")
        year = day.year - (day.month < 7)
        season = f"{year % 100:02d}{(year + 1) % 100:02d}"
        history = self.current if day > self.last_day else replay_history(self.df, day, production=self.production)
        last_used = self.last_day if day > self.last_day else self.df.loc[self.df["Date"] < day, "Date"].max()
        features = history.features(home_team, away_team, league, day, season)
        lineups = {"Home": [], "Away": []}
        if self.archive is not None:
            for side, team, opponent in (("Home", home_team, "Away"), ("Away", away_team, "Home")):
                pool = self.archive.candidates(
                    team, league, day_number(day), side == "Home", features[f"{opponent}_Elo"],
                    (available or {}).get(side),
                )
                selection = predict_side(pool, self.ranker)
                features.update(
                    {f"{side}_XI_{key}": val for key, val in lineup_features(pool, selection).items()}
                )
                lineups[side] = [
                    {"player_id": pool.ids[i], "name": self.archive.names.get(pool.ids[i], str(pool.ids[i])),
                     "position": pool.positions[i] or None}
                    for i in selection
                ]
        X = np.array([[features.get(col, 0.) for col in self.feature_cols]], dtype=np.float32)
        if isinstance(self.model, list):
            counts = predict_counts(self.model, X)[0]
        else:
            counts = np.asarray(self.model.predict(X)).reshape(-1).clip(min=.01)
        probabilities = self.outcome.probabilities(counts[None, :], X, self.feature_cols)[0]
        rho = float(bounded_rho(counts[0], counts[1], self.outcome.score_rho))
        grid = coherent_score_grid(counts[0], counts[1], probabilities, rho)
        over, under = get_over_under(grid)
        btts_yes, btts_no = get_btts(grid)
        draw_aware_pick = outcome_picks(probabilities[None, :], self.outcome.draw_ratio)[0]
        result = {
            "predictions": {TARGET_LABELS[target]: round(float(value), 2) for target, value in zip(TARGET_COLUMNS, counts)},
            "predicted_xi": lineups,
            "model": self.model_name,
            "outcome_model": self.outcome.method,
            "outcome_probabilities": dict(zip(OUTCOMES, probabilities.tolist())),
            "outcome_pick": OUTCOMES[probabilities.argmax()],
            "draw_aware_pick": OUTCOMES[draw_aware_pick],
            "markets": {"over_2_5": over, "under_2_5": under, "btts_yes": btts_yes, "btts_no": btts_no},
            "history_through": last_used.date().isoformat() if pd.notna(last_used) else None,
            "model_trained_through": self.trained_through,
            "out_of_sample": day.date().isoformat() > self.trained_through if self.trained_through else None,
        }
        if self.production is not None:
            result["event_history_coverage"] = {
                "xg": features["Pre_XGCoverage"],
                "set_piece_xg": features["Pre_SetPieceCoverage"],
            }
        return result

    def predict_fixture(self, home_team, away_team, league="", date=None):
        return self.forecast(home_team, away_team, league, date)["predictions"]

    def get_known_teams(self, league=""):
        data = self.df if not league else self.df.loc[self.df["League"] == league]
        return sorted(set(data["HomeTeam"]).union(data["AwayTeam"]))


_predictor: Optional[MatchPredictor] = None


def init_predictor(enriched_df, elo_engine, feature_cols, model, model_name="Best"):
    """Initialize a predictor from in-memory model and match history."""
    global _predictor
    _predictor = MatchPredictor(enriched_df, feature_cols, model, model_name)


def init_saved_predictor(df, *, availability=None, player_model=False, production_model=False,
                         augmented_model=False, target_ensemble=False, model_path=MODEL_PATH):
    """Load the validation-selected model and lineup ranker."""
    global _predictor
    if sum((player_model, production_model, augmented_model, target_ensemble)) > 1:
        raise ValueError("Choose one forecast model")
    bundle = load_forecast(model_path)
    archive = bundle["archive"]
    if availability is not None and archive is not None:
        for fixture, statuses in load_availability(availability).items():
            archive.availability.setdefault(fixture, {}).update(statuses)
    model = bundle
    if player_model:
        model = bundle.get("player_model")
    if production_model:
        model = bundle.get("production_model")
    if augmented_model:
        model = bundle.get("augmented_model")
    if target_ensemble:
        model = bundle.get("target_ensemble")
    if model is None:
        raise ValueError("The selected model is missing from this artifact. Train with the corresponding feature tier.")
    needs_production_history = any(column.startswith("Pre_") for column in model["columns"])
    _predictor = MatchPredictor(
        df, model["columns"], model["models"], model["name"], archive=archive, ranker=bundle["ranker"],
        outcome=model.get("outcome"), trained_through=bundle.get("trained_through"),
        production=bundle.get("production_history") if needs_production_history else None,
    )
    return _predictor


def forecast_fixture(home_team, away_team, league="", date=None, *, available=None):
    if _predictor is None:
        raise RuntimeError("Predictor not initialized. Train first with python main.py.")
    return _predictor.forecast(home_team, away_team, league, date, available=available)


def predict_fixture(home_team, away_team, league="", date=None):
    return forecast_fixture(home_team, away_team, league, date)["predictions"]


def get_known_teams(league=""):
    if _predictor is None:
        raise RuntimeError("Predictor not initialized. Train first with python main.py.")
    return _predictor.get_known_teams(league)
