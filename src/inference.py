"""Forecast fixtures using exactly the same feature logic as training."""

from typing import Optional

import numpy as np
import pandas as pd

from src.config import TARGET_COLUMNS, TARGET_LABELS
from src.forecast_model import load_forecast, predict_counts
from src.lineup import day_number, lineup_features, load_availability, predict_side
from src.match_history import fixture_day, replay_history

class MatchPredictor:
    def __init__(self, df, feature_cols, model, model_name="Best", *, archive=None, ranker=None):
        self.df = df
        self.feature_cols = feature_cols
        self.model = model
        self.model_name = model_name
        self.archive = archive
        self.ranker = ranker
        self.last_day = df["Date"].max()
        self.current = replay_history(df, self.last_day + pd.Timedelta(days=1))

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
        year = day.year - (day.month < 7)
        season = f"{year % 100:02d}{(year + 1) % 100:02d}"
        history = self.current if day > self.last_day else replay_history(self.df, day)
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
        return {
            "predictions": {TARGET_LABELS[target]: round(float(value), 2) for target, value in zip(TARGET_COLUMNS, counts)},
            "predicted_xi": lineups,
            "model": self.model_name,
            "history_through": last_used.date().isoformat() if pd.notna(last_used) else None,
        }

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


def init_saved_predictor(df, *, availability=None, player_model=False):
    """Load the validation-selected model and lineup ranker."""
    global _predictor
    bundle = load_forecast()
    archive = bundle["archive"]
    if availability is not None and archive is not None:
        for fixture, statuses in load_availability(availability).items():
            archive.availability.setdefault(fixture, {}).update(statuses)
    model = bundle.get("player_model") if player_model else bundle
    if model is None:
        raise ValueError("Train with player data before selecting the lineup-aware model.")
    _predictor = MatchPredictor(
        df, model["columns"], model["models"], model["name"], archive=archive, ranker=bundle["ranker"]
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
