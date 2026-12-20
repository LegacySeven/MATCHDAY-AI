"""
api_sync.py — Keeps the historical dataset current by fetching recent
completed fixtures from API-Football.

The football-data.co.uk CSVs we train on can lag days or weeks behind.
This module bridges that gap:

  1. Detects the last date in our existing dataset
  2. Fetches all completed fixtures since then from API-Football
  3. Fetches per-match statistics (shots, corners) for each fixture
  4. Converts everything into the exact same DataFrame format as our CSVs
  5. Appends the new rows so Elo / form / rest days are truly current

Typical cost: ~15-30 API requests per sync (1 per league for fixtures,
plus 1 per new match for statistics). Well within the 100/day free quota
if run once daily.
"""

import logging
from datetime import date as date_cls, timedelta
from typing import Optional

import pandas as pd

from src.api_football import (
    get_completed_fixtures,
    get_fixture_statistics,
    LEAGUE_IDS,
)
from src.data_ingestion import MATCH_KEY
from src.player_data import team_key

logger = logging.getLogger(__name__)

# Map API-Football season year to our season code format
def _season_to_code(year: int) -> str:
    """Convert API-Football season year (e.g. 2024) to our code (e.g. '2425')."""
    short_start = str(year)[-2:]
    short_end = str(year + 1)[-2:]
    return f"{short_start}{short_end}"


def _extract_stat(team_stats: list, stat_name: str) -> Optional[int]:
    """
    Extract a single stat value from API-Football's statistics response.

    The stats come as a list of {"type": "...", "value": ...} dicts.
    Returns None if the stat isn't found.
    """
    for item in team_stats:
        if item.get("type") == stat_name:
            val = item.get("value")
            if val is not None:
                return int(val) if isinstance(val, (int, float)) else None
            return None
    return None


def _fixture_to_row(fixture: dict, match_stats: list, league_name: str) -> Optional[dict]:
    """
    Convert a single API-Football fixture + its statistics into a dict
    matching our CSV column format.

    Returns None if the fixture can't be converted (e.g. missing data).
    """
    try:
        teams = fixture["teams"]
        fixture_info = fixture["fixture"]
        goals = fixture.get("score", {}).get("fulltime") or {}
        if goals.get("home") is None or goals.get("away") is None:
            if fixture_info.get("status", {}).get("short") != "FT":
                return None
            goals = fixture["goals"]

        home_team = teams["home"]["name"]
        away_team = teams["away"]["name"]
        home_goals = goals["home"]
        away_goals = goals["away"]

        if home_goals is None or away_goals is None:
            return None

        # Full-time result
        if home_goals > away_goals:
            ftr = "H"
        elif home_goals < away_goals:
            ftr = "A"
        else:
            ftr = "D"

        # Parse date
        match_date = fixture_info["date"][:10]  # "2025-03-15T20:00:00+00:00" -> "2025-03-15"

        # Season code
        season_year = fixture["league"]["season"]
        season_code = _season_to_code(season_year)

        # Extract statistics (shots, corners, etc.)
        home_stats = []
        away_stats = []
        for block in match_stats:
            if block["team"]["id"] == teams["home"]["id"]:
                home_stats = block.get("statistics", [])
            elif block["team"]["id"] == teams["away"]["id"]:
                away_stats = block.get("statistics", [])

        row = {
            "Date": pd.Timestamp(match_date),
            "HomeTeam": home_team,
            "AwayTeam": away_team,
            "FTHG": int(home_goals),
            "FTAG": int(away_goals),
            "FTR": ftr,
            "HS": _extract_stat(home_stats, "Total Shots"),
            "AS": _extract_stat(away_stats, "Total Shots"),
            "HST": _extract_stat(home_stats, "Shots on Goal"),
            "AST": _extract_stat(away_stats, "Shots on Goal"),
            "HC": _extract_stat(home_stats, "Corner Kicks"),
            "AC": _extract_stat(away_stats, "Corner Kicks"),
            "HF": _extract_stat(home_stats, "Fouls"),
            "AF": _extract_stat(away_stats, "Fouls"),
            "HY": _extract_stat(home_stats, "Yellow Cards"),
            "AY": _extract_stat(away_stats, "Yellow Cards"),
            "HR": _extract_stat(home_stats, "Red Cards"),
            "AR": _extract_stat(away_stats, "Red Cards"),
            "League": league_name,
            "Season": season_code,
        }
        return row

    except (KeyError, TypeError, ValueError) as e:
        logger.warning("Could not parse fixture: %s", e)
        return None


def sync_recent_fixtures(
    existing_df: pd.DataFrame,
    max_days_back: int = 30,
) -> pd.DataFrame:
    """
    Fetch completed fixtures since the last date in existing_df and
    append them. Returns the updated DataFrame.

    Args:
        existing_df: The current dataset (from load_all_data()).
        max_days_back: Safety cap — don't look further back than this.

    Returns:
        Updated DataFrame with new rows appended and sorted by date.
    """
    if max_days_back <= 0:
        return existing_df
    today = date_cls.today()
    earliest = today - timedelta(days=max_days_back - 1)
    existing_keys = set(existing_df[MATCH_KEY].itertuples(index=False, name=None))
    new_rows = []

    for league_name in LEAGUE_IDS:
        league = existing_df.loc[existing_df["League"] == league_name]
        last_date = league["Date"].max()
        start = max(earliest, last_date.date()) if pd.notna(last_date) else earliest
        if start > today:
            continue
        team_names = set(league["HomeTeam"]) | set(league["AwayTeam"])
        by_alias = {}
        for team in team_names:
            by_alias.setdefault(team_key(team), []).append(team)
        try:
            fixtures = get_completed_fixtures(league_name, start.isoformat(), today.isoformat())
            logger.info(
                "%s: %d completed fixtures since %s",
                league_name, len(fixtures), start,
            )

            for fx in fixtures:
                row = _fixture_to_row(fx, [], league_name)
                if row is None:
                    continue
                for side in ("HomeTeam", "AwayTeam"):
                    aliases = by_alias.get(team_key(row[side]), [])
                    if len(aliases) == 1 and row[side] not in team_names:
                        row[side] = aliases[0]
                key = tuple(row[column] for column in MATCH_KEY)
                if key in existing_keys or row["HomeTeam"] == row["AwayTeam"]:
                    continue
                if not start <= row["Date"].date() <= today:
                    continue
                fixture_id = fx["fixture"]["id"]
                try:
                    stats = get_fixture_statistics(fixture_id)
                    enriched = _fixture_to_row(fx, stats, league_name)
                    if enriched is not None:
                        for stat in ("HS", "AS", "HST", "AST", "HC", "AC", "HF", "AF", "HY", "AY", "HR", "AR"):
                            row[stat] = enriched[stat]
                except Exception as e:
                    logger.warning("Could not fetch stats for fixture %d: %s", fixture_id, e)
                new_rows.append(row)
                existing_keys.add(key)

        except Exception as e:
            logger.error("Failed to sync %s: %s", league_name, e)

    if not new_rows:
        return existing_df

    new_df = pd.DataFrame(new_rows)

    combined = pd.concat([existing_df, new_df], ignore_index=True).sort_values(MATCH_KEY).reset_index(drop=True)

    logger.info(
        "Updated dataset: %d matches (was %d, +%d new)",
        len(combined), len(existing_df), len(combined) - len(existing_df),
    )
    return combined
