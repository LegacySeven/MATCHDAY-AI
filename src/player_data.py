"""Load and align the public Transfermarkt snapshot with match results."""

import json
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import pandas as pd
import requests

from src.config import DATA_PROCESSED_DIR

logger = logging.getLogger(__name__)
ARCHIVE_DIR = Path(DATA_PROCESSED_DIR) / "transfermarkt"
ARCHIVE_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data"
ABSENCE_ARCHIVE = Path(DATA_PROCESSED_DIR) / "availability-data.zip"
ABSENCE_URL = "https://codeload.github.com/withqwerty/availability-data/zip/refs/heads/main"
TABLES = ("games", "game_lineups", "appearances", "player_valuations", "players", "transfers")
COMPETITIONS = {
    "GB1": "EPL", "GB2": "English Championship", "ES1": "La Liga", "L1": "Bundesliga",
    "IT1": "Serie A", "FR1": "Ligue 1", "NL1": "Eredivisie", "PO1": "Liga Portugal",
    "TR1": "Süper Lig", "BE1": "Belgian Pro League", "GR1": "Super League (Greece)",
    "SC1": "Scottish Premiership", "TS1": "Czech First League", "PL1": "Ekstraklasa",
    "DK1": "Danish Superliga",
}
ALIASES = {
    "man united": "manchester united", "man city": "manchester city",
    "newcastle": "newcastle united", "tottenham": "tottenham hotspur",
    "wolves": "wolverhampton wanderers", "west ham": "west ham united",
    "brighton": "brighton hove albion", "nott m forest": "nottingham forest",
    "leicester": "leicester city", "leeds": "leeds united", "sheffield united": "sheffield united",
    "ath bilbao": "athletic bilbao", "athletic club": "athletic bilbao", "ath madrid": "atletico madrid",
    "betis": "real betis", "sociedad": "real sociedad", "vallecano": "rayo vallecano",
    "celta": "celta de vigo", "valladolid": "real valladolid", "espanol": "espanyol",
    "gijon": "sporting gijon", "sp gijon": "sporting gijon", "sp braga": "braga",
    "sp lisbon": "sporting cp", "moreirense": "moreirense", "paris sg": "paris saint germain",
    "st etienne": "saint etienne", "etienne": "saint etienne", "paris saint germain": "paris saint germain",
    "bayern munich": "bayern munchen", "bayern munich ii": "bayern munchen ii",
    "m gladbach": "borussia monchengladbach", "mgladbach": "borussia monchengladbach",
    "dortmund": "borussia dortmund", "leverkusen": "bayer leverkusen", "bayer 04 leverkusen": "bayer leverkusen",
    "ein frankfurt": "eintracht frankfurt", "rb leipzig": "leipzig", "werder bremen": "bremen",
    "union berlin": "union berlin", "inter milan": "inter", "internazionale": "inter",
    "ac milan": "milan", "hellas verona": "verona", "spezia calcio": "spezia",
    "nac breda": "breda", "az alkmaar": "alkmaar", "psv eindhoven": "eindhoven",
    "nec nijmegen": "nijmegen", "heracles almelo": "heracles", "fortuna sittard": "for sittard",
    "feyenoord rotterdam": "feyenoord", "anderlecht": "anderlecht", "club brugge": "club brugge",
    "rangers": "glasgow rangers", "celtic": "celtic glasgow", "hearts": "heart of midlothian",
}
CLUB_WORDS = re.compile(r"\b(?:afc|fc|sc|ssc|ac|as|us|rc|cf|ud|cd|vfb|vfl|sv|tsg|fsv|spvgg|calcio)\b")


def _download_if_missing(url, path):
    if path.exists() and path.stat().st_size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s", path.name)
    temp_path = None
    try:
        with requests.get(url, timeout=(15, 120), stream=True) as response:
            response.raise_for_status()
            with NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temp_path = Path(output.name)
                for chunk in response.iter_content(1024 * 1024):
                    output.write(chunk)
        temp_path.replace(path)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def fetch_archive(directory=ARCHIVE_DIR, absence_path=ABSENCE_ARCHIVE):
    directory = Path(directory)
    for table in TABLES:
        path = directory / f"{table}.csv.gz"
        _download_if_missing(f"{ARCHIVE_URL}/{path.name}", path)
    if absence_path is not None:
        _download_if_missing(ABSENCE_URL, absence_path)


def past_match_absences(matched, archive_path):
    """Index completed prior match statuses. The archive's recovery dates are unused."""
    if archive_path is None or not Path(archive_path).exists():
        return {}
    fixture_days = {}
    duplicate_keys = set()
    for row in matched.itertuples(index=False):
        round_number = re.fullmatch(r"(\d+)\. Matchday", str(row.round))
        if not round_number:
            continue
        for club_id, team in ((row.home_club_id, row.HomeTeam), (row.away_club_id, row.AwayTeam)):
            key = (row.competition_id, int(row.season), int(club_id), round_number[1])
            if key in fixture_days:
                duplicate_keys.add(key)
            fixture_days[key] = (team, row.Date.toordinal())
    for key in duplicate_keys:
        del fixture_days[key]
    absence_types = {"injured": 1, "suspended": 2, "national_team": 3}
    absences = {}
    with ZipFile(archive_path) as archive:
        for path in archive.namelist():
            if "/raw/" not in path or not path.endswith(".json"):
                continue
            club = json.loads(archive.read(path))
            league = path.split("/raw/", 1)[1].split("/", 1)[0]
            for competition in club["competitions"]:
                if competition["code"] != league:
                    continue
                prefix = (league, int(club["season"]), int(club["tmId"]))
                for player in competition["players"]:
                    if not player.get("tmId"):
                        continue
                    player_id = int(player["tmId"])
                    for match in player["matches"]:
                        fixture = fixture_days.get((*prefix, str(match["round"])))
                        status = absence_types.get(match["status"])
                        if status and fixture:
                            absences.setdefault(fixture, {})[player_id] = status
    logger.info("Loaded %d prior club-match absence records", len(absences))
    return absences


def team_key(name):
    text = unicodedata.normalize("NFKD", str(name).casefold()).encode("ascii", "ignore").decode()
    text = " ".join(re.findall(r"[a-z0-9]+", text))
    text = " ".join(CLUB_WORDS.sub(" ", text).split())
    return ALIASES.get(text, text)


def read_table(directory, table, columns, *, game_ids=None, player_ids=None):
    directory = Path(directory)
    path = directory / f"{table}.csv.gz"
    if not path.exists():
        path = directory / f"{table}.csv"
    chunks = pd.read_csv(path, usecols=columns, chunksize=200_000)
    filtered = []
    for chunk in chunks:
        if game_ids is not None:
            chunk = chunk.loc[chunk["game_id"].isin(game_ids)]
        if player_ids is not None:
            chunk = chunk.loc[chunk["player_id"].isin(player_ids)]
        filtered.append(chunk)
    return pd.concat(filtered, ignore_index=True)


def match_archive_games(raw, directory):
    cols = ["game_id", "competition_id", "season", "round", "date", "home_club_id", "away_club_id",
            "home_club_name", "away_club_name", "home_club_goals", "away_club_goals"]
    games = read_table(directory, "games", cols)
    games["Date"] = pd.to_datetime(games["date"], errors="coerce")
    games["League"] = games["competition_id"].map(COMPETITIONS)
    games = games.dropna(subset=["Date", "League", "home_club_name", "away_club_name"])
    games = games.loc[games["Date"].between(raw["Date"].min(), raw["Date"].max())].copy()
    keys = ["Date", "League", "home_key", "away_key"]
    left = raw[["Date", "League", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]].copy()
    for side in ("home", "away"):
        games[f"{side}_key"] = games[f"{side}_club_name"].map(team_key)
        left[f"{side}_key"] = left[f"{side.title()}Team"].map(team_key)
    # Establish stable club IDs with unambiguous fixture names on the same date.
    exact = left.merge(games, on=keys, validate="many_to_many")
    exact = exact.loc[~exact.duplicated(["League", "Date", "HomeTeam", "AwayTeam"], keep=False)]
    aliases = {}
    votes = {}
    for side in ("home", "away"):
        for league, team, club_id in exact[["League", f"{side.title()}Team", f"{side}_club_id"]].itertuples(index=False, name=None):
            votes.setdefault((league, team), Counter())[int(club_id)] += 1
    for (league, team), counts in votes.items():
        if len(counts) == 1:
            aliases[league, team] = next(iter(counts))
    # A one-sided exact match can identify an alias when an individual team
    # plays only one league fixture per day. Require repeated, unanimous evidence
    # and use scores only to reject bad record links.
    extra = {}
    for side, other in (("home", "away"), ("away", "home")):
        uid = ["League", "Date", f"{side}_club_id"]
        lookup = games.drop_duplicates(uid, keep=False)
        linked = left.assign(**{
            f"{side}_club_id": [aliases.get((league, team)) for league, team in zip(left["League"], left[f"{side.title()}Team"])]
        }).dropna(subset=[f"{side}_club_id"]).merge(lookup, on=uid)
        linked = linked.loc[(linked["FTHG"] == linked["home_club_goals"]) & (linked["FTAG"] == linked["away_club_goals"])]
        for league, team, club in linked[["League", f"{other.title()}Team", f"{other}_club_id"]].itertuples(index=False, name=None):
            extra.setdefault((league, team), Counter())[int(club)] += 1
    for key, counts in extra.items():
        if len(counts) == 1 and counts.total() >= 3:
            aliases.setdefault(key, next(iter(counts)))
    for side in ("home", "away"):
        left[f"{side}_club_id"] = [aliases.get((league, team)) for league, team in zip(left["League"], left[f"{side.title()}Team"])]
    uid = ["League", "Date", "home_club_id", "away_club_id"]
    left = left.dropna(subset=uid)
    games = games.drop_duplicates(uid, keep=False)
    merged = left.merge(games, on=uid, validate="many_to_one")
    merged = merged.loc[(merged["FTHG"] == merged["home_club_goals"]) & (merged["FTAG"] == merged["away_club_goals"])]
    logger.info("Linked %d of %d match rows to Transfermarkt", len(merged), len(raw))
    return merged
