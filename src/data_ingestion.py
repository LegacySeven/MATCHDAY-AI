"""
data_ingestion.py — Automated download and loading of historical match data
from Football-Data.co.uk.

Downloads CSV files for each (season, league) pair, caches them in
``data/raw/``, and returns a single consolidated DataFrame.
"""

import io
import os
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import pandas as pd
import numpy as np
import requests

from src.config import (
    BASE_URL,
    LEAGUE_CODES,
    SEASON_CODES,
    SEASON_LABELS,
    RAW_COLUMNS,
    DATA_RAW_DIR,
    DATA_PROCESSED_DIR,
    TEST_SEASON,
)

logger = logging.getLogger(__name__)
MATCH_KEY = ["Date", "League", "HomeTeam", "AwayTeam"]
RECENT_DIR = Path(DATA_PROCESSED_DIR) / "recent"


def _build_url(season: str, league_code: str) -> str:
    """Construct the download URL for a given season and league."""
    return BASE_URL.format(season=season, league_code=league_code)


def _download_csv(url: str, cache_path: str) -> pd.DataFrame:
    """
    Download a CSV from *url*.  If *cache_path* already exists on disk,
    load from cache instead.
    """
    if os.path.exists(cache_path):
        logger.info("Cache hit: %s", cache_path)
        return pd.read_csv(cache_path, encoding="utf-8", encoding_errors="replace")

    logger.info("Downloading %s …", url)
    response = requests.get(url, timeout=30)
    response.raise_for_status()

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "wb") as fh:
        fh.write(response.content)

    return pd.read_csv(
        io.StringIO(response.content.decode("utf-8", errors="replace"))
    )


def _parse_date(date_series: pd.Series) -> pd.Series:
    """Robustly parse dates in dd/mm/yyyy or dd/mm/yy format."""
    return pd.to_datetime(date_series, dayfirst=True, format="mixed", errors="coerce").dt.normalize()


def _clean_dataframe(df: pd.DataFrame, league: str, season: str) -> pd.DataFrame:
    """
    Keep only needed columns, parse dates, coerce numerics, drop
    incomplete rows, and attach league / season metadata.
    """
    essential = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]
    missing = set(essential) - set(df.columns)
    if missing:
        raise ValueError(f"{league} {season} missing required columns: {sorted(missing)}")
    df = df.reindex(columns=RAW_COLUMNS).copy()
    df["Date"] = _parse_date(df["Date"])
    for col in ("HomeTeam", "AwayTeam"):
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    for col in RAW_COLUMNS[3:]:
        if col != "FTR":
            values = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
            df[col] = values.where((values >= 0) & (values % 1 == 0))

    valid = df[essential].notna().all(axis=1) & df["HomeTeam"].ne(df["AwayTeam"]).fillna(False)
    if (~valid).any():
        logger.warning("%s %s: discarded %d rows without a valid completed fixture", league, season, (~valid).sum())
    df = df.loc[valid].copy()
    result = np.select([df["FTHG"] > df["FTAG"], df["FTHG"] < df["FTAG"]], ["H", "A"], default="D")
    mismatches = (df["FTR"].notna() & df["FTR"].ne(result)).sum()
    if mismatches:
        logger.warning("%s %s: corrected %d score/result mismatches", league, season, mismatches)
    df["FTR"] = result
    for shots, on_target in (("HS", "HST"), ("AS", "AST")):
        inconsistent = df[on_target] > df[shots]
        if inconsistent.any():
            logger.warning("%s %s: discarded %d inconsistent total-shot values in %s", league, season, inconsistent.sum(), shots)
            df.loc[inconsistent, shots] = np.nan

    df["League"] = league
    df["Season"] = season
    return df


def load_all_data(
    leagues: Optional[dict] = None,
    seasons: Optional[list] = None,
    *,
    strict: bool = False,
) -> pd.DataFrame:
    """
    Download and consolidate match data across all leagues and seasons.

    Returns a single DataFrame sorted chronologically with a clean index.
    """
    leagues = leagues or LEAGUE_CODES
    seasons = seasons or SEASON_CODES

    frames = []
    for league_name, league_code in leagues.items():
        for season in seasons:
            url = _build_url(season, league_code)
            cache_path = os.path.join(DATA_RAW_DIR, f"{league_code}_{season}.csv")

            try:
                raw = _download_csv(url, cache_path)
                cleaned = _clean_dataframe(raw, league_name, season)
                if cleaned.empty:
                    raise ValueError("No valid completed fixtures")
                frames.append(cleaned)
                logger.debug(
                    "Loaded %d matches — %s %s",
                    len(cleaned), league_name, SEASON_LABELS.get(season, season),
                )
            except requests.HTTPError as exc:
                if strict:
                    raise
                logger.error("HTTP error for %s %s: %s", league_name, season, exc)
            except Exception as exc:
                if strict:
                    raise
                logger.error("Failed to load %s %s: %s", league_name, season, exc)

    if not frames:
        raise RuntimeError("No data loaded — check network and URLs.")

    combined = pd.concat(frames, ignore_index=True)
    conflicts = combined.groupby(MATCH_KEY)[["FTHG", "FTAG"]].transform("nunique").gt(1).any(axis=1)
    if conflicts.any():
        logger.warning("Discarded %d records with contradictory duplicate scores", conflicts.sum())
    combined = combined.loc[~conflicts].copy()
    duplicate_count = combined.duplicated(MATCH_KEY).sum()
    if duplicate_count:
        logger.warning("Consolidating %d duplicate match rows", duplicate_count)
        combined = combined.groupby(MATCH_KEY, as_index=False, sort=False).first()
    combined = combined.sort_values(MATCH_KEY).reset_index(drop=True)

    logger.info(
        "Total dataset: %d matches  |  %d leagues  |  %d seasons",
        len(combined), len(leagues), len(seasons),
    )
    return combined


def load_recent_matches(history):
    """Append downloaded newer match results, leaving the training archive untouched."""
    frames = [history]
    for league, code in LEAGUE_CODES.items():
        for path in sorted(RECENT_DIR.glob(f"{code}_*.csv")):
            season = path.stem.split("_")[-1]
            if not season.isdigit() or len(season) != 4 or season <= TEST_SEASON:
                continue
            try:
                downloaded = pd.read_csv(path, encoding="utf-8", encoding_errors="replace")
                frames.append(_clean_dataframe(downloaded, league, season))
            except (OSError, ValueError, pd.errors.ParserError) as exc:
                logger.warning("Ignoring invalid recent results cache %s: %s", path.name, exc)
    return (pd.concat(frames, ignore_index=True).drop_duplicates(MATCH_KEY)
            .sort_values(MATCH_KEY).reset_index(drop=True))


def refresh_recent_matches():
    """Cache newer provider seasons, replacing a file only after parsing succeeds."""
    today = pd.Timestamp.now()
    start_year = today.year - (today.month < 7)
    RECENT_DIR.mkdir(parents=True, exist_ok=True)
    for year in range(2000 + int(TEST_SEASON[:2]) + 1, start_year + 1):
        season = f"{year % 100:02d}{(year + 1) % 100:02d}"
        for league, code in LEAGUE_CODES.items():
            path = RECENT_DIR / f"{code}_{season}.csv"
            if year < start_year and path.exists():
                continue
            try:
                response = requests.get(_build_url(season, code), timeout=15)
                response.raise_for_status()
                frame = pd.read_csv(io.BytesIO(response.content), encoding_errors="replace")
                if _clean_dataframe(frame, league, season).empty:
                    continue
                with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                    temp = Path(output.name)
                    output.write(response.content)
                try:
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
            except (OSError, requests.RequestException, ValueError, pd.errors.ParserError) as exc:
                logger.warning("Could not refresh %s %s: %s", league, season, exc)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh-recent", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = load_all_data()
    if args.refresh_recent:
        refresh_recent_matches()
        df = load_recent_matches(df)
    print(f"\nShape: {df.shape}")
    print(df.head(10).to_string(index=False))
