"""Compact pre-match features with chronological competition priors."""

from bisect import bisect_left
from collections import defaultdict, deque
from math import isfinite, log, log1p, sqrt

from src.config import DEFAULT_REST_DAYS

CORE_COLUMNS = (
    "Elo_Diff", "Pre_HomeGoalStrength", "Pre_AwayGoalStrength", "Pre_HomeVenue",
    "Pre_RestDelta", "Pre_Load14Delta", "Pre_Load15To21Delta", "Pre_Cup7Delta",
    "Pre_SeasonPointsDelta", "Pre_Travel",
)
EVENT_COLUMNS = (
    "Pre_HomeXGStrength", "Pre_AwayXGStrength", "Pre_HomeSetPiece",
    "Pre_AwaySetPiece", "Pre_XGCoverage", "Pre_SetPieceCoverage",
)
SQUAD_COLUMNS = (
    "Home_XI_Known", "Away_XI_Known", "Home_XI_MinutesUnavailable",
    "Away_XI_MinutesUnavailable", "Home_XI_CoStartRate", "Away_XI_CoStartRate",
    "Home_XI_BenchValueGap", "Away_XI_BenchValueGap",
)


def shrink(total, n, prior, exposure):
    return (total + exposure * prior) / (n + exposure)


def observed_rate(matches, column, prior, exposure):
    values = [match[column] for match in matches if isfinite(match[column])]
    return shrink(sum(values), len(values), prior, exposure), len(values)


class ProductionHistory:
    def __init__(self, events=None, calendar=None):
        self.events = events or {}
        self.calendar = calendar or {}
        self.records = defaultdict(lambda: deque(maxlen=12))
        self.venues = defaultdict(lambda: deque(maxlen=10))
        self.competitions = defaultdict(lambda: [0, 0., 0., 0, 0., 0, 0.])

    def _load(self, team, day):
        dates = self.calendar.get(team, ())
        prior_cups = dates[bisect_left(dates, day - 21):bisect_left(dates, day)]
        league_days = [row[0] for row in self.records[team]]
        days = set(league_days).union(prior_cups)
        rest = min(90, day - max(days)) if days else DEFAULT_REST_DAYS
        past14 = sum(day - d <= 14 for d in days)
        older = sum(14 < day - d <= 21 for d in days)
        cup7 = sum(day - d <= 7 for d in prior_cups)
        return rest, past14, older, cup7

    def features(self, home, away, league, date, existing):
        day = date.toordinal()
        n, hg, ag, nx, xg, ns, set_xg = self.competitions[league]
        home_prior = shrink(hg, n, 1.50, 45)
        away_prior = shrink(ag, n, 1.20, 45)
        goal_prior = (home_prior + away_prior) / 2
        xg_prior = shrink(xg, nx, 1.35, 45)
        set_prior = shrink(set_xg, ns, .24, 45)
        h = [row for row in self.records[home] if day - row[0] <= 180]
        a = [row for row in self.records[away] if day - row[0] <= 180]
        home_attack, _ = observed_rate(h, 1, goal_prior, 6)
        away_attack, _ = observed_rate(a, 1, goal_prior, 6)
        home_conceded, _ = observed_rate(h, 2, goal_prior, 6)
        away_conceded, _ = observed_rate(a, 2, goal_prior, 6)
        home_venue_goals = self.venues[home, True]
        away_venue_goals = self.venues[home, False]
        venue_prior = shrink(sum(home_venue_goals), len(home_venue_goals), home_prior, 14) / shrink(
            sum(away_venue_goals), len(away_venue_goals), away_prior, 14,
        )
        differences = [h_value - a_value for h_value, a_value in zip(self._load(home, day), self._load(away, day))]
        output = dict(zip(("Pre_RestDelta", "Pre_Load14Delta", "Pre_Load15To21Delta", "Pre_Cup7Delta"), differences))
        output.update(
            Pre_HomeGoalStrength=sqrt(home_attack * away_conceded),
            Pre_AwayGoalStrength=sqrt(away_attack * home_conceded),
            Pre_HomeVenue=log(venue_prior),
            Pre_SeasonPointsDelta=existing["Home_SeasonPPG"] - existing["Away_SeasonPPG"],
            Pre_Travel=log1p(existing["Travel_Distance"]),
        )
        for stat, first, prior, exposure in (("XGStrength", 3, xg_prior, 8), ("SetPiece", 5, set_prior, 16)):
            h_for, h_n = observed_rate(h, first, prior, exposure)
            h_against, _ = observed_rate(h, first + 1, prior, exposure)
            a_for, a_n = observed_rate(a, first, prior, exposure)
            a_against, _ = observed_rate(a, first + 1, prior, exposure)
            output[f"Pre_Home{stat}"] = sqrt(h_for * a_against)
            output[f"Pre_Away{stat}"] = sqrt(a_for * h_against)
            coverage = "XG" if first == 3 else "SetPiece"
            output[f"Pre_{coverage}Coverage"] = (h_n + a_n) / 24
        return output

    def observe(self, row):
        day = row.Date.toordinal()
        home, away = row.HomeTeam, row.AwayTeam
        hxg, axg, hset, aset = self.events.get((row.Date, row.League, home, away), (float("nan"),) * 4)
        self.records[home].append((day, row.FTHG, row.FTAG, hxg, axg, hset, aset))
        self.records[away].append((day, row.FTAG, row.FTHG, axg, hxg, aset, hset))
        self.venues[home, True].append(row.FTHG)
        self.venues[away, False].append(row.FTAG)
        totals = self.competitions[row.League]
        totals[0] += 1
        totals[1] += row.FTHG
        totals[2] += row.FTAG
        if isfinite(hxg) and isfinite(axg):
            totals[3] += 2
            totals[4] += hxg + axg
        if isfinite(hset) and isfinite(aset):
            totals[5] += 2
            totals[6] += hset + aset
