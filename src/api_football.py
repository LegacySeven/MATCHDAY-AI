"""
api_football.py — API-Football client with aggressive local JSON caching.

Handles:
  - Fetching today's/upcoming fixtures for value-bet comparisons
  - Fetching completed fixtures to keep the dataset current (data sync)
  - Fetching pre-match bookmaker odds
  - Protecting the 100 req/day free-tier quota via file-based caching
"""

import os
import json
import logging
import time
from datetime import date as date_cls, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, List, Optional

import requests
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

API_KEY = os.getenv("API_FOOTBALL_KEY")
API_HOST = os.getenv("API_FOOTBALL_HOST", "v3.football.api-sports.io")
BASE_URL = f"https://{API_HOST}"
HEADERS = {"x-apisports-key": API_KEY}

CACHE_DIR = "data/api_cache"
os.makedirs(CACHE_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────
# League ID mapping — covers all 15 leagues we model, plus the top 5
# are prioritised for live odds (free-tier quota protection).
# ─────────────────────────────────────────────────────────────────────

LEAGUE_IDS: Dict[str, int] = {
    # Top 5
    "EPL": 39,
    "La Liga": 140,
    "Bundesliga": 78,
    "Serie A": 135,
    "Ligue 1": 61,
    # Additional modelled leagues
    "Eredivisie": 88,
    "Liga Portugal": 94,
    "Süper Lig": 203,
    "Belgian Pro League": 144,
    "Super League (Greece)": 197,
    "Scottish Premiership": 179,
    "English Championship": 40,
    "Czech First League": 345,
    "Ekstraklasa": 106,
    "Danish Superliga": 119,
}

# Subset for live odds (top 5 only — protects free quota)
ODDS_LEAGUE_IDS: Dict[str, int] = {
    k: v for k, v in LEAGUE_IDS.items()
    if k in ("EPL", "La Liga", "Bundesliga", "Serie A", "Ligue 1")
}


def _season_year(iso_date: str) -> int:
    """Return the starting year of the European league season."""
    y, m, _ = map(int, iso_date.split("-"))
    return y if m >= 7 else y - 1


def _cached_get(url: str, params: dict, cache_key: str, force_refresh: bool = False, max_age=None) -> dict:
    """Use a file cache with optional expiry for changing provider responses."""
    path = Path(CACHE_DIR) / f"{cache_key}.json"
    if not force_refresh:
        try:
            fresh = max_age is None or time.time() - path.stat().st_mtime < max_age
            if fresh:
                with path.open(encoding="utf-8") as fh:
                    data = json.load(fh)
                if not data.get("errors"):
                    logger.debug("Cache hit: %s", path)
                    return data
        except (OSError, ValueError):
            pass

    if not API_KEY or API_KEY == "your_api_football_key_here":
        raise RuntimeError("Set API_FOOTBALL_KEY in .env to fetch live data.")

    resp = requests.get(url, headers=HEADERS, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json()

    # Log remaining quota
    remaining = resp.headers.get("x-ratelimit-requests-remaining", "?")
    logger.info("API request OK — %s remaining today", remaining)

    if data.get("errors"):
        raise RuntimeError("API-Football rejected the request. Check API credentials, plan coverage and quota.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as fh:
        temp = Path(fh.name)
        json.dump(data, fh)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return data


# ═══════════════════════════════════════════════════════════════════════
# 1. Upcoming fixtures (for value-bet predictions)
# ═══════════════════════════════════════════════════════════════════════

def get_fixtures_today(league_name: str, target_date: Optional[str] = None) -> List[dict]:
    """Fetch fixtures for a specific date (defaults to today)."""
    league_id = LEAGUE_IDS.get(league_name)
    if league_id is None:
        raise ValueError(f"Unsupported league: {league_name}")

    target_date = target_date or date_cls.today().isoformat()
    cache_key = f"fixtures_{league_id}_{target_date}"
    data = _cached_get(
        f"{BASE_URL}/fixtures",
        params={"league": league_id, "date": target_date, "season": _season_year(target_date)},
        cache_key=cache_key,
        max_age=300,
    )
    return data.get("response", [])


# ═══════════════════════════════════════════════════════════════════════
# 2. Completed fixtures (for data sync — keeping dataset current)
# ═══════════════════════════════════════════════════════════════════════

def get_completed_fixtures(
    league_name: str,
    from_date: str,
    to_date: Optional[str] = None,
) -> List[dict]:
    """
    Fetch all FINISHED fixtures for a league between from_date and to_date.

    Uses the /fixtures endpoint with status=FT-AET-PEN to only get
    completed matches (Full Time, After Extra Time, Penalties).
    Results are cached per league+date-range.
    """
    league_id = LEAGUE_IDS.get(league_name)
    if league_id is None:
        raise ValueError(f"Unsupported league: {league_name}")

    start = date_cls.fromisoformat(from_date)
    end = date_cls.fromisoformat(to_date) if to_date else date_cls.today()
    fixtures = []
    while start <= end:
        season = _season_year(start.isoformat())
        segment_end = min(end, date_cls(season + 1, 6, 30))
        data = _cached_get(
            f"{BASE_URL}/fixtures",
            params={
                "league": league_id, "season": season, "from": start.isoformat(),
                "to": segment_end.isoformat(), "status": "FT-AET-PEN",
            },
            cache_key=f"completed_{league_id}_{start}_{segment_end}",
            max_age=900,
        )
        fixtures.extend(data.get("response", []))
        start = segment_end + timedelta(days=1)
    return fixtures


def get_fixture_statistics(fixture_id: int) -> List[dict]:
    """
    Fetch per-team match statistics (shots, corners, etc.) for a
    completed fixture. Returns list of team stat blocks.
    """
    data = _cached_get(
        f"{BASE_URL}/fixtures/statistics",
        params={"fixture": fixture_id},
        cache_key=f"stats_{fixture_id}",
    )
    return data.get("response", [])


# ═══════════════════════════════════════════════════════════════════════
# 3. Odds (for value-bet comparison)
# ═══════════════════════════════════════════════════════════════════════

def get_odds_for_fixture(fixture_id: int) -> List[dict]:
    """Fetch bookmaker pre-match odds for a fixture."""
    data = _cached_get(
        f"{BASE_URL}/odds",
        params={"fixture": fixture_id},
        cache_key=f"odds_{fixture_id}",
        max_age=300,
    )
    response = data.get("response", [])
    return response[0].get("bookmakers", []) if response else []
