"""Source adapters for historical expected goals and completed cup fixtures."""

import argparse
import logging
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, SEASON_CODES
from src.player_data import _download_if_missing, match_archive_games, read_table, team_key

logger = logging.getLogger(__name__)
EVENT_DIR = Path(DATA_PROCESSED_DIR) / "understat"
EVENT_LEAGUES = {"epl": "EPL", "la-liga": "La Liga", "serie-a": "Serie A",
                 "bundesliga": "Bundesliga", "ligue-1": "Ligue 1"}
CUP_IDS = {"CL", "CLQ", "EL", "ELQ", "ECL", "ECLQ"}
SET_PIECES = {"FromCorner", "SetPiece", "DirectFreekick"}
EVENT_FIELDS = ["home_xg", "away_xg", "home_set_piece", "away_set_piece"]


def fetch_events(directory=EVENT_DIR):
    first = 2000 + int(SEASON_CODES[0][:2])
    last = 2000 + int(SEASON_CODES[-1][:2]) + 1
    for league in EVENT_LEAGUES:
        for year in range(first, last + 1):
            for table in ("fixtures", "shots"):
                url = f"https://www.xgtables.io/history/{league}/{year}/{table}.csv"
                _download_if_missing(url, Path(directory) / f"{league}_{year}_{table}.csv")


def _season_events(fixtures_path, shots_path):
    fixtures = pd.read_csv(fixtures_path, usecols=[
        "fixture_id", "date", "home", "away", "score", "home_xg", "away_xg", "totals_unreliable",
    ])
    unreliable = fixtures["totals_unreliable"].astype(str).str.casefold().isin(("true", "1"))
    fixtures = fixtures.loc[~unreliable & ~fixtures["fixture_id"].duplicated(keep=False)].copy()
    fixtures["Date"] = pd.to_datetime(fixtures["date"], format="%Y-%m-%d", errors="coerce")
    counts = fixtures["score"].str.extract(r"^\s*(\d+)\s*[-–:]\s*(\d+)\s*$").astype(float)
    fixtures[["FTHG", "FTAG"]] = counts
    for side in ("home", "away"):
        fixtures[f"{side}_key"] = fixtures[side].map(team_key)
        fixtures[f"{side}_xg"] = pd.to_numeric(fixtures[f"{side}_xg"], errors="coerce")
    valid_xg = fixtures[["home_xg", "away_xg"]].ge(0) & np.isfinite(fixtures[["home_xg", "away_xg"]])
    fixtures = fixtures.loc[valid_xg.all(axis=1)].dropna(subset=["Date", "FTHG", "FTAG"])
    if shots_path.exists():
        shots = pd.read_csv(shots_path, usecols=["fixture_id", "shot_id", "side", "situation", "understat_xg"])
        shots = shots.drop_duplicates(["fixture_id", "shot_id"]).loc[lambda data: data["side"].isin(("h", "a"))]
        shots["understat_xg"] = pd.to_numeric(shots["understat_xg"], errors="coerce")
        valid = shots["understat_xg"].between(0, 1) & shots["situation"].notna()
        invalid_fixtures = set(shots.loc[~valid, "fixture_id"])
        shots = shots.loc[valid & ~shots["fixture_id"].isin(invalid_fixtures)].copy()
        shots["set_piece"] = shots["understat_xg"].where(shots["situation"].isin(SET_PIECES), 0.)
        totals = shots.groupby(["fixture_id", "side"])["set_piece"].sum().unstack(fill_value=0)
        totals = totals.reindex(columns=["h", "a"], fill_value=0).set_axis(EVENT_FIELDS[2:], axis=1)
        fixtures = fixtures.merge(totals, on="fixture_id", how="left", validate="one_to_one")
    else:
        fixtures = fixtures.assign(home_set_piece=np.nan, away_set_piece=np.nan)
    return fixtures


def load_event_history(matches, directory=EVENT_DIR):
    """Join same-date, same-club matches and reject ambiguous or contradictory records."""
    frames = []
    directory = Path(directory)
    for slug, league in EVENT_LEAGUES.items():
        for path in sorted(directory.glob(f"{slug}_*_fixtures.csv")):
            shots = directory / path.name.replace("_fixtures.csv", "_shots.csv")
            frames.append(_season_events(path, shots).assign(League=league))
    if not frames:
        return {}
    source = pd.concat(frames, ignore_index=True)
    keys = ["Date", "League", "home_key", "away_key"]
    source = source.loc[~source.duplicated(keys, keep=False)]
    core = ["Date", "League", "HomeTeam", "AwayTeam"]
    matches = matches[core + ["FTHG", "FTAG"]].copy()
    matches["home_key"] = matches["HomeTeam"].map(team_key)
    matches["away_key"] = matches["AwayTeam"].map(team_key)
    matches = matches.loc[~matches.duplicated(keys, keep=False)]
    linked = matches.merge(source[keys + ["FTHG", "FTAG"] + EVENT_FIELDS],
                           on=keys + ["FTHG", "FTAG"], validate="one_to_one")
    logger.info("Linked %d Understat matches with xG and %d with set-piece xG", len(linked),
                linked["home_set_piece"].notna().sum())
    return {tuple(row[:4]): tuple(row[4:]) for row in linked[core + EVENT_FIELDS].itertuples(index=False, name=None)}


def load_cup_calendar(matches, directory):
    """Link completed cup dates by stable club IDs established by the existing match join."""
    directory = Path(directory)
    if not any((directory / name).exists() for name in ("games.csv.gz", "games.csv")):
        return {}
    matched = match_archive_games(matches, directory)
    club_ids = defaultdict(set)
    for row in matched.itertuples(index=False):
        club_ids[row.HomeTeam].add(row.home_club_id)
        club_ids[row.AwayTeam].add(row.away_club_id)
    games = read_table(directory, "games", [
        "competition_id", "competition_type", "date", "home_club_id", "away_club_id",
        "home_club_goals", "away_club_goals",
    ])
    dates = pd.to_datetime(games["date"], errors="coerce")
    cups = games["competition_id"].isin(CUP_IDS) | games["competition_type"].eq("domestic_cup")
    completed = games["home_club_goals"].notna() & games["away_club_goals"].notna() & dates.notna()
    calendar = defaultdict(set)
    for row in games.loc[cups & completed].assign(Date=dates).itertuples(index=False):
        for club_id in (row.home_club_id, row.away_club_id):
            calendar[club_id].add(row.Date.toordinal())
    return {team: tuple(sorted(calendar[next(iter(ids))])) for team, ids in club_ids.items() if len(ids) == 1}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=EVENT_DIR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    fetch_events(args.directory)
