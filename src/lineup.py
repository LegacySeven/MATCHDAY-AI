"""Predict starting elevens and turn them into pre-match team features."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import TEST_SEASON
from src.match_history import fixture_day
from src.player_data import ABSENCE_ARCHIVE, ARCHIVE_DIR, match_archive_games, past_match_absences, read_table

POSITIONS = ("GK", "DEF", "MID", "FWD")
FEATURES = ("Known", "SquadSize", "PriorStarts", "Continuity", "Age", "LogValue",
            "ValueCoverage", "MinutesLast14", "GoalsAssistsPer90", "KnownOut", "PriorAbsences")
PRODUCTION_XI_FEATURES = ("MinutesUnavailable", "CoStartRate", "BenchValueGap")
RANK_FEATURE_COUNT = 17 + 3
AVAILABILITY_COLUMNS = ["League", "Team", "MatchDate", "AsOf", "PlayerId", "Available"]


def broad_position(position):
    position = str(position).casefold()
    if "keeper" in position:
        return "GK"
    if any(word in position for word in ("back", "defender", "sweeper")):
        return "DEF"
    if "midfield" in position:
        return "MID"
    if any(word in position for word in ("wing", "forward", "striker", "attack")):
        return "FWD"
    return ""


def day_number(value):
    return fixture_day(value).toordinal()


def dated_records(frame, date_column, value_column):
    frame = frame.assign(day=pd.to_datetime(frame[date_column], errors="coerce").dt.date)
    frame = frame.dropna(subset=["day", value_column]).sort_values("day")
    return {
        int(pid): (tuple(d.toordinal() for d in group["day"]), tuple(group[value_column]))
        for pid, group in frame.groupby("player_id", sort=False)
    }


def value_before(series, day, fallback=0):
    if series:
        dates, values = series
        idx = bisect_left(dates, day) - 1
        if idx >= 0:
            return values[idx]
    return fallback


def load_availability(path):
    if path is None:
        return {}
    frame = pd.read_csv(path, usecols=AVAILABILITY_COLUMNS)
    frame["MatchDate"] = pd.to_datetime(frame["MatchDate"], errors="raise").dt.normalize()
    frame["AsOf"] = pd.to_datetime(frame["AsOf"], errors="raise", utc=True)
    frame["Available"] = frame["Available"].astype(str).str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if frame[AVAILABILITY_COLUMNS].isna().any().any():
        raise ValueError("Availability rows require a team, fixture date, timestamp, player ID and true/false status")
    frame = frame.loc[frame["AsOf"].dt.tz_localize(None).dt.normalize() < frame["MatchDate"]]
    frame = frame.sort_values("AsOf", kind="stable").drop_duplicates(
        ["League", "Team", "MatchDate", "PlayerId"], keep="last"
    )
    return {
        (league, team, day_number(date)): dict(zip(group["PlayerId"].astype(int), group["Available"]))
        for (league, team, date), group in frame.groupby(["League", "Team", "MatchDate"])
    }


@dataclass
class Squad:
    club_id: int
    players: dict
    starters: frozenset


@dataclass
class Candidates:
    ids: list
    positions: list
    values: np.ndarray
    unavailable: int
    previous: frozenset
    unavailable_minutes: float = 0.
    recent_starters: tuple = ()


class PlayerArchive:
    def __init__(self, raw, directory=ARCHIVE_DIR, availability=None, absence_archive=ABSENCE_ARCHIVE):
        self.availability = load_availability(availability)
        directory = Path(directory)
        matched = match_archive_games(raw, directory)
        self.absences = past_match_absences(matched, absence_archive)
        games = set(matched["game_id"])
        lineups = read_table(directory, "game_lineups", [
            "game_id", "club_id", "player_id", "player_name", "type", "position"
        ], game_ids=games).dropna(subset=["player_id", "club_id"])
        lineups["starter"] = lineups["type"].str.lower().str.startswith("start", na=False)
        lineups["role"] = lineups["position"].map(broad_position)
        lineups = lineups.sort_values("starter", ascending=False).drop_duplicates(["game_id", "club_id", "player_id"])
        self.names = lineups.dropna(subset=["player_name"]).drop_duplicates("player_id").set_index("player_id")["player_name"].to_dict()
        ids = set(lineups["player_id"])
        apps = read_table(directory, "appearances", [
            "game_id", "player_club_id", "player_id", "minutes_played", "goals", "assists"
        ], game_ids=games, player_ids=ids).drop_duplicates(["game_id", "player_club_id", "player_id"])
        apps = apps.rename(columns={"player_club_id": "club_id"})
        lineups = lineups.merge(apps, on=["game_id", "club_id", "player_id"], how="left")
        for col in ("minutes_played", "goals", "assists"):
            lineups[col] = lineups[col].fillna(0).clip(lower=0)
        squads = {}
        for key, group in lineups.groupby(["game_id", "club_id"], sort=False):
            players = {
                int(pid): (role, start, minutes, goals + assists)
                for pid, role, start, minutes, goals, assists in group[
                    ["player_id", "role", "starter", "minutes_played", "goals", "assists"]
                ].itertuples(index=False, name=None)
            }
            starters = frozenset(pid for pid, data in players.items() if data[1])
            if len(starters) == 11:
                squads[key] = Squad(int(key[1]), players, starters)
        self.fixtures = {}
        self.histories = defaultdict(dict)
        for row in matched.itertuples(index=False):
            day = day_number(row.Date)
            for team, club_id in ((row.HomeTeam, row.home_club_id), (row.AwayTeam, row.away_club_id)):
                squad = squads.get((row.game_id, club_id))
                if squad:
                    self.histories[team][day] = squad
                    self.fixtures[row.League, team, day] = squad
        self.days = {team: sorted(history) for team, history in self.histories.items()}
        valuations = read_table(directory, "player_valuations", ["player_id", "date", "market_value_in_eur"])
        self.values = dated_records(valuations, "date", "market_value_in_eur")
        transfers = read_table(directory, "transfers", ["player_id", "transfer_date", "to_club_id"])
        self.transfers = dated_records(transfers, "transfer_date", "to_club_id")
        transfers["day"] = pd.to_datetime(transfers["transfer_date"], errors="coerce").dt.date
        transfers = transfers.dropna(subset=["player_id", "to_club_id", "day"])
        self.arrivals = {
            int(club): sorted((date.toordinal(), int(pid)) for date, pid in zip(group["day"], group["player_id"]))
            for club, group in transfers.groupby("to_club_id", sort=False)
        }
        profiles = read_table(directory, "players", ["player_id", "name", "date_of_birth"])
        self.names.update(profiles.dropna(subset=["name"]).set_index("player_id")["name"].to_dict())
        births = pd.to_datetime(profiles["date_of_birth"], errors="coerce")
        self.births = {int(pid): dob.toordinal() for pid, dob in zip(profiles["player_id"], births) if pd.notna(dob)}

    def candidates(self, team, league, day, home, opponent_elo, available_ids=None):
        days = self.days.get(team, [])
        end = bisect_left(days, day)
        past = [d for d in days[max(0, end - 8):end] if day - d <= 90]
        recent = self.histories.get(team, {})
        club = recent[days[end - 1]].club_id if end else None
        previous = recent[past[-1]].starters if past else frozenset()
        statuses = self.availability.get((league, team, day), {})
        reported_absences = self.absences.get((team, past[-1]), {}) if past and day - past[-1] <= 21 else {}
        records = defaultdict(list)
        for date in past:
            for pid, stats in recent[date].players.items():
                records[pid].append((date, *stats))
        arrivals = self.arrivals.get(club, [])
        first = bisect_left(arrivals, (day - 90, 0))
        last = bisect_left(arrivals, (day, 0))
        for _, pid in arrivals[first:last]:
            if value_before(self.transfers.get(pid), day) == club:
                records.setdefault(pid, [])
        allowed = None if available_ids is None else set(available_ids)
        if allowed is not None:
            for pid in allowed:
                records.setdefault(pid, [])
        for pid, available in statuses.items():
            if available:
                records.setdefault(pid, [])
        ids, positions, values = [], [], []
        known_out = 0
        unavailable_minutes = 0.
        for pid, games in sorted(records.items()):
            minutes = sum(g[3] for g in games)
            if statuses.get(pid) is False:
                known_out += 1
                unavailable_minutes += min(90, minutes / max(1, len(past)))
                continue
            if allowed is not None and pid not in allowed:
                unavailable_minutes += min(90, minutes / max(1, len(past)))
                continue
            last = games[-1][0] if games else day - 90
            transferred_to = value_before(self.transfers.get(pid), day, club)
            if games and allowed is None and not statuses.get(pid) and transferred_to != club:
                # A recorded selection after the transfer is stronger evidence of membership.
                transfer_dates, _ = self.transfers[pid]
                if transfer_dates[bisect_left(transfer_dates, day) - 1] > last:
                    known_out += 1
                    unavailable_minutes += min(90, minutes / max(1, len(past)))
                    continue
            role = next((game[1] for game in reversed(games) if game[1]), "")
            starts = sum(g[2] for g in games)
            ga = sum(g[4] for g in games)
            recent_mins = sum(g[3] for g in games if day - g[0] <= 14)
            age = (day - self.births[pid]) / 365.25 if pid in self.births else 26.
            value = float(value_before(self.values.get(pid), day))
            ids.append(pid)
            positions.append(role)
            values.append([
                starts / max(1, len(past)), float(pid in previous), len(games) / max(1, len(past)),
                (day - last) / 90, recent_mins / 90, np.log1p(value / 1_000_000),
                age, minutes / (max(1, len(past)) * 90), 90 * ga / (minutes + 450),
                float(home), (opponent_elo - 1500) / 100,
                *(float(role == position) for position in POSITIONS),
                float(home and pid in previous), (opponent_elo - 1500) / 100 * starts / max(1, len(past)),
                *(float(reported_absences.get(pid) == kind) for kind in (1, 2, 3)),
            ])
        return Candidates(
            ids, positions, np.asarray(values, dtype=np.float32).reshape(-1, RANK_FEATURE_COUNT),
            known_out, previous, unavailable_minutes, tuple(recent[d].starters for d in past),
        )


def choose_xi(candidates, scores):
    ranked = sorted(range(len(scores)), key=lambda idx: (-scores[idx], candidates.ids[idx]))
    selected = []
    # Keep one goalkeeper when the available roster identifies one.
    keeper = next((idx for idx in ranked if candidates.positions[idx] == "GK"), None)
    if keeper is not None:
        selected.append(keeper)
    selected.extend(idx for idx in ranked if candidates.positions[idx] != "GK")
    return selected[:11]


def lineup_features(candidates, selected):
    co_start, bench_gap = 0., 0.
    if len(selected) < 11:
        stats = [0.] * len(FEATURES)
    else:
        matrix = candidates.values[selected]
        stats = [1., len(candidates.ids), matrix[:, 0].mean(), matrix[:, 1].mean(),
                 matrix[:, 6].mean(), matrix[:, 5].mean(), (matrix[:, 5] > 0).mean(),
                 matrix[:, 4].mean(), matrix[:, 8].mean(), candidates.unavailable,
                 candidates.values[:, -3:].sum()]
        chosen = {candidates.ids[index] for index in selected}
        shared = [len(chosen & starters) for starters in candidates.recent_starters]
        if shared:
            co_start = sum(count * (count - 1) for count in shared) / (110 * len(shared))
        selected_indices = set(selected)
        bench = sorted((v[5] for index, v in enumerate(candidates.values)
                        if index not in selected_indices and v[5] > 0), reverse=True)[:5]
        starter_values = matrix[matrix[:, 5] > 0, 5]
        if bench and len(starter_values):
            bench_gap = starter_values.mean() - np.mean(bench)
    return dict(zip(
        FEATURES + PRODUCTION_XI_FEATURES, stats + [candidates.unavailable_minutes, co_start, bench_gap],
    ))


def predict_side(candidates, ranker):
    if not candidates.ids:
        return []
    scores = candidates.values[:, 0] + candidates.values[:, 1] * 0.5 - candidates.values[:, 3] * 0.05
    if ranker is not None:
        scores = ranker.predict_proba(candidates.values)[:, 1]
    return choose_xi(candidates, scores)


def build_player_features(matches, archive, test_cutoff):
    """Use expanding prior-season rankers for match training and freeze the test ranker."""
    examples = []
    for row in matches.itertuples(index=False):
        day = day_number(row.Date)
        sides = []
        for side, team, opp_elo in (
            ("Home", row.HomeTeam, row.Away_Elo), ("Away", row.AwayTeam, row.Home_Elo)
        ):
            actual = archive.fixtures.get((row.League, team, day))
            pool = archive.candidates(team, row.League, day, side == "Home", opp_elo)
            sides.append((pool, actual.starters if actual else None))
        examples.append(sides)

    feature_count = len(FEATURES + PRODUCTION_XI_FEATURES)
    columns = [f"{side}_XI_{name}" for side in ("Home", "Away") for name in FEATURES + PRODUCTION_XI_FEATURES]
    values = np.zeros((len(matches), len(columns)), dtype=np.float32)
    # Fixed calendar cutoffs also handle the overlapping 2019/20 and 2020/21 schedules.
    blocks = matches["Date"].dt.year.to_numpy() - (matches["Date"].dt.month.to_numpy() < 7)
    before_test = (matches["Date"] < test_cutoff).to_numpy()
    test_rows = (matches["Season"] == TEST_SEASON).to_numpy()
    train_x, train_y = [], []
    report = defaultdict(list)
    season_values = matches["Season"].to_numpy()
    per_season = {season: Counter() for season in season_values[~before_test]}
    ranker = None
    for block in sorted(set(blocks)):
        indices = np.flatnonzero(blocks == block)
        if train_x and (before_test[indices].any() or test_rows[indices].any()):
            ranker = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
            ranker.fit(np.concatenate(train_x), np.concatenate(train_y))
        pools = [pool for idx in indices for pool, _ in examples[idx] if pool.ids]
        scores = None
        if ranker is not None and pools:
            batch = np.concatenate([pool.values for pool in pools])
            boundaries = np.cumsum([len(pool.ids) for pool in pools])[:-1]
            scores = iter(np.split(ranker.predict_proba(batch)[:, 1], boundaries))
        for idx in indices:
            for n, (pool, actual) in enumerate(examples[idx]):
                offset = n * feature_count
                if not pool.ids:
                    values[idx, offset:offset + feature_count] = list(lineup_features(pool, []).values())
                    if actual and not before_test[idx]:
                        per_season[season_values[idx]]["labelled_sides"] += 1
                    if actual and test_rows[idx]:
                        report["observed"].append(0)
                    continue
                selected = choose_xi(pool, next(scores)) if scores is not None else predict_side(pool, None)
                values[idx, offset:offset + feature_count] = list(lineup_features(pool, selected).values())
                if actual and not before_test[idx]:
                    chosen = {pool.ids[i] for i in selected}
                    season = per_season[season_values[idx]]
                    season["labelled_sides"] += 1
                    season["sides_with_candidates"] += 1
                    season["selected"] += len(chosen)
                    season["correct"] += len(actual & chosen)
                    season["correct_last_xi"] += len(actual & pool.previous)
                    season["exact_xis"] += int(chosen == actual)
                if actual and test_rows[idx]:
                    report["observed"].append(1)
                    chosen = set(pool.ids[i] for i in selected)
                    report["hits"].append(len(actual & chosen))
                    report["selected"].append(len(chosen))
                    report["previous_hits"].append(len(actual & pool.previous))
                    report["candidate_hits"].append(len(actual & set(pool.ids)))
                if actual and before_test[idx]:
                    train_x.append(pool.values)
                    train_y.append(np.asarray([pid in actual for pid in pool.ids], dtype=np.int8))
    metrics = {
        "test_sides_with_actual_xi": len(report["observed"]),
        "test_sides_with_candidates": sum(report["observed"]),
        "starter_precision": sum(report["hits"]) / max(1, sum(report["selected"])),
        "starters_correct_per_team": sum(report["hits"]) / max(1, len(report["observed"])),
        "previous_xi_correct_same_sample": sum(report["previous_hits"]) / max(1, len(report["observed"])),
        "candidate_recall": sum(report["candidate_hits"]) / max(1, len(report["observed"]) * 11),
        "by_season": {
            season: {
                "fixture_sides": int(np.count_nonzero((season_values == season) & ~before_test)) * 2,
                "labelled_sides": scores["labelled_sides"],
                "sides_with_candidates": scores["sides_with_candidates"],
                "starter_precision": scores["correct"] / scores["selected"] if scores["selected"] else None,
                "starters_correct_per_team": scores["correct"] / scores["labelled_sides"] if scores["labelled_sides"] else None,
                "previous_xi_correct_per_team": scores["correct_last_xi"] / scores["labelled_sides"] if scores["labelled_sides"] else None,
                "exact_xis": scores["exact_xis"],
            }
            for season, scores in per_season.items()
        },
    }
    return pd.DataFrame(values, columns=columns, index=matches.index), ranker, metrics
