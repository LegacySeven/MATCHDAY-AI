"""Historical match state shared by batch training and fixture forecasts."""

from collections import defaultdict, deque
from math import isfinite

import numpy as np
import pandas as pd

from src.config import DEFAULT_REST_DAYS, HOME_ADVANTAGE, INITIAL_ELO, K_FACTOR, LEAGUE_CODES
from src.elo import EloEngine
from src.geography import calculate_travel_distance
from src.production_features import ProductionHistory

VENUE_STATS = ("GF", "GA", "SoT_For", "SoT_Against", "Corners_For", "Corners_Against", "PPG")
RECENT_STATS = VENUE_STATS + ("Shots_For", "Shots_Against", "Fouls", "Cards", "Opp_Elo")
PRIORS = dict(zip(RECENT_STATS, (1.35, 1.35, 4.2, 4.2, 5, 5, 1.3, 11.5, 11.5, 12, 2, INITIAL_ELO)))


def fixture_day(date):
    return pd.Timestamp(date).tz_localize(None).normalize()


def mean_stat(records, stat):
    values = [record[stat] for record in records if isfinite(record[stat])]
    return float(np.mean(values)) if values else PRIORS[stat]


class MatchHistory:
    def __init__(self, production=None):
        self.elo = EloEngine(k=K_FACTOR, home_adv=HOME_ADVANTAGE, initial=INITIAL_ELO)
        self.recent = defaultdict(lambda: deque(maxlen=10))
        self.venue = defaultdict(lambda: deque(maxlen=5))
        self.h2h = defaultdict(lambda: deque(maxlen=10))
        self.season = defaultdict(lambda: [0, 0, 0])
        self.travel = {}
        self.production = ProductionHistory(*production) if production is not None else None

    def features(self, home, away, league, date, season):
        day = fixture_day(date)
        features = {}
        ratings = [self.elo.get_rating(team) for team in (home, away)]
        features.update(Home_Elo=ratings[0], Away_Elo=ratings[1], Elo_Diff=ratings[0] - ratings[1])
        for side, team in (("Home", home), ("Away", away)):
            games = list(self.recent[team])
            venue = self.venue[team, side]
            for stat in VENUE_STATS:
                label = f"{side}_PPG_{side}_roll5" if stat == "PPG" else f"{side}_{stat}_roll5"
                features[label] = mean_stat(venue, stat)
            features[f"{side}_PPG_roll5"] = mean_stat(games[-5:], "PPG")
            for stat in RECENT_STATS:
                if stat != "PPG":
                    features[f"{side}_Overall_{stat}_roll5"] = mean_stat(games[-5:], stat)
            features[f"{side}_Overall_PPG_roll10"] = mean_stat(games, "PPG")
            features[f"{side}_RestDays"] = min(90, (day - games[-1]["Date"]).days) if games else DEFAULT_REST_DAYS
            features[f"{side}_MatchesLast14"] = sum((day - game["Date"]).days <= 14 for game in games)
            points, goal_diff, played = self.season[league, season, team]
            features[f"{side}_SeasonPPG"] = (points + 5.2) / (played + 4)
            features[f"{side}_SeasonGoalDiff"] = goal_diff / (played + 4)
            features[f"{side}_SeasonPlayed"] = played
        meetings = self.h2h[frozenset((home, away))]
        scores = [(hg, ag) if ht == home else (ag, hg) for ht, hg, ag in meetings]
        count = len(scores)
        features.update(
            H2H_HomeWinRate=sum(h > a for h, a in scores) / count if count else .5,
            H2H_DrawRate=sum(h == a for h, a in scores) / count if count else 0.,
            H2H_AwayWinRate=sum(h < a for h, a in scores) / count if count else .5,
            H2H_HomeGoals_Mean=sum(h for h, _ in scores) / count if count else 1.,
            H2H_AwayGoals_Mean=sum(a for _, a in scores) / count if count else 1.,
            H2H_Matches=count,
        )
        pair = tuple(sorted((home, away)))
        if pair not in self.travel:
            self.travel[pair] = calculate_travel_distance(home, away, lookup=False)
        distance = self.travel[pair]
        features["Travel_Distance"] = distance if isfinite(distance) else 200.
        features["Travel_Known"] = float(isfinite(distance))
        for known_league, code in LEAGUE_CODES.items():
            features[f"League_{code}"] = float(league == known_league)
        if self.production is not None:
            features.update(self.production.features(home, away, league, day, features))
        return features

    def observe_day(self, rows):
        # All features and opponent strength use the state before this calendar day.
        for row in rows:
            self._observe(row)
        for row in rows:
            self.elo.update(row.HomeTeam, row.AwayTeam, row.FTHG, row.FTAG)

    def _observe(self, row):
        for side, team, opponent, own, other in (
            ("Home", row.HomeTeam, row.AwayTeam, "H", "A"),
            ("Away", row.AwayTeam, row.HomeTeam, "A", "H"),
        ):
            gf, ga = getattr(row, f"FT{own}G"), getattr(row, f"FT{other}G")
            stats = {
                "Date": row.Date, "GF": gf, "GA": ga, "PPG": 3 if gf > ga else int(gf == ga),
                "SoT_For": getattr(row, f"{own}ST", np.nan),
                "SoT_Against": getattr(row, f"{other}ST", np.nan),
                "Corners_For": getattr(row, f"{own}C", np.nan),
                "Corners_Against": getattr(row, f"{other}C", np.nan),
                "Shots_For": getattr(row, f"{own}S", np.nan),
                "Shots_Against": getattr(row, f"{other}S", np.nan),
                "Fouls": getattr(row, f"{own}F", np.nan),
                "Cards": getattr(row, f"{own}Y", np.nan) + 2 * getattr(row, f"{own}R", np.nan),
                "Opp_Elo": self.elo.get_rating(opponent),
            }
            self.recent[team].append(stats)
            self.venue[team, side].append(stats)
            table = self.season[row.League, row.Season, team]
            table[0] += stats["PPG"]
            table[1] += gf - ga
            table[2] += 1
        self.h2h[frozenset((row.HomeTeam, row.AwayTeam))].append((row.HomeTeam, row.FTHG, row.FTAG))
        if self.production is not None:
            self.production.observe(row)


def build_match_features(df, *, production=None):
    ordered = df.sort_values(["Date", "League", "HomeTeam", "AwayTeam"]).reset_index(drop=True)
    history = MatchHistory(production)
    records = []
    for date, block in ordered.groupby("Date", sort=False):
        rows = list(block.itertuples(index=False))
        records.extend(history.features(row.HomeTeam, row.AwayTeam, row.League, date, row.Season) for row in rows)
        history.observe_day(rows)
    features = pd.DataFrame.from_records(records)
    return pd.concat([ordered, features], axis=1), history, features.columns.tolist()


def replay_history(df, before, *, production=None):
    history = MatchHistory(production)
    past = df.loc[df["Date"] < fixture_day(before)]
    for _, block in past.groupby("Date", sort=True):
        history.observe_day(list(block.itertuples(index=False)))
    return history
