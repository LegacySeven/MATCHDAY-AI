import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_ingestion import _clean_dataframe
from src.lineup import PlayerArchive, Squad, day_number, lineup_features, load_availability, predict_side
from src.match_history import build_match_features, replay_history


class PrematchTests(unittest.TestCase):
    def test_invalid_scores_are_removed_and_missing_targets_are_retained(self):
        results = pd.DataFrame({
            "Date": ["03/09/23", "04/09/23", "05/09/23"],
            "HomeTeam": ["A", "A", "A"], "AwayTeam": ["B", "C", "D"],
            "FTHG": [2, -1, 0], "FTAG": [1, 0, 0], "FTR": ["A", "D", "D"],
            "HST": [3, None, None],
        })
        clean = _clean_dataframe(results, "EPL", "2324")
        self.assertEqual(clean["FTR"].tolist(), ["H", "D"])
        self.assertEqual(clean["Date"].iloc[0], pd.Timestamp("2023-09-03"))
        self.assertTrue(clean["HC"].isna().all())
        self.assertTrue(pd.isna(clean["HST"].iloc[-1]))

    def test_training_and_inference_use_the_same_prior_days(self):
        results = pd.DataFrame({
            "Date": ["03/09/23", "04/09/23", "04/09/23", "05/09/23"],
            "HomeTeam": ["A", "A", "A", "A"], "AwayTeam": ["B", "C", "D", "E"],
            "FTHG": [2, 4, 9, 7], "FTAG": [1, 0, 0, 0],
        })
        raw = _clean_dataframe(results, "EPL", "2324")
        enriched, _, columns = build_match_features(raw)
        day = pd.Timestamp("2023-09-04")
        history = replay_history(raw, day)
        for team in ("C", "D"):
            fixture = enriched.loc[enriched["AwayTeam"] == team].iloc[0]
            forecast = history.features("A", team, "EPL", day, "2324")
            self.assertEqual(forecast["Home_GF_roll5"], 2)
            self.assertEqual(fixture[columns].to_dict(), {col: forecast[col] for col in columns})

    def test_availability_uses_latest_prior_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "availability.csv"
            path.write_text(
                "League,Team,MatchDate,AsOf,PlayerId,Available\n"
                "EPL,Arsenal,2024-09-10,2024-09-08T12:00:00Z,1,true\n"
                "EPL,Arsenal,2024-09-10,2024-09-09T12:00:00Z,1,false\n"
                "EPL,Arsenal,2024-09-10,2024-09-10T12:00:00Z,1,true\n",
                encoding="utf-8",
            )
            self.assertEqual(load_availability(path)["EPL", "Arsenal", day_number("2024-09-10")], {1: False})

    def test_predicted_lineup_excludes_confirmed_absence_and_future_squad(self):
        archive = PlayerArchive.__new__(PlayerArchive)
        day = day_number("2024-09-10")
        starters = frozenset(range(1, 12))
        squad = {pid: ("GK" if pid == 1 else "MID", pid in starters, 90, 0) for pid in range(1, 15)}
        later = {**squad, 50: ("MID", True, 90, 0)}
        archive.histories = {"A": {day - 7: Squad(1, squad, starters), day: Squad(1, later, starters)}}
        archive.days = {"A": [day - 7, day]}
        archive.availability = {("EPL", "A", day): {2: False}}
        archive.absences = archive.arrivals = archive.transfers = archive.births = archive.values = {}
        pool = archive.candidates("A", "EPL", day, True, 1500)
        selected = [pool.ids[i] for i in predict_side(pool, None)]
        self.assertEqual(len(selected), 11)
        self.assertIn(1, selected)
        self.assertNotIn(2, selected)
        self.assertNotIn(50, pool.ids)
        self.assertEqual(lineup_features(pool, predict_side(pool, None))["MinutesUnavailable"], 90.)


if __name__ == "__main__":
    unittest.main()
