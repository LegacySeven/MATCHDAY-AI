import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.event_history import load_event_history
from src.match_history import build_match_features, replay_history
from src.production_features import CORE_COLUMNS, EVENT_COLUMNS, shrink


class ProductionFeaturesTests(unittest.TestCase):
    def test_shrinkage_uses_the_prior_until_results_arrive(self):
        self.assertEqual(shrink(0, 0, .25, 12), .25)
        self.assertAlmostEqual(shrink(1, 1, .25, 12), 4 / 13)

    def test_same_day_events_and_cups_are_excluded_and_live_matches_batch(self):
        rows = pd.DataFrame([
            ("2024-01-02", "A", "B", 1, 0),
            ("2024-01-05", "C", "B", 0, 0),
            ("2024-01-05", "A", "B", 3, 1),
            ("2024-02-01", "A", "B", 1, 1),
        ], columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        rows["Date"] = pd.to_datetime(rows["Date"])
        rows = rows.assign(League="EPL", Season="2324")
        jan2, jan4, jan5, feb1 = map(pd.Timestamp, ["2024-01-02", "2024-01-04", "2024-01-05", "2024-02-01"])
        events = {(jan2, "EPL", "A", "B"): (1.7, .7, .3, .1),
                  (jan5, "EPL", "A", "B"): (9., 8., 5., 4.)}
        context = (events, {"A": (jan4.toordinal(), jan5.toordinal(), feb1.toordinal())})
        batch, _, _ = build_match_features(rows, production=context)
        features = batch.loc[(batch.Date == jan5) & (batch.HomeTeam == "A")].iloc[0]
        previous_only = replay_history(rows, jan5, production=({key: events[key] for key in events if key[0] < jan5},
                                                               {"A": (jan4.toordinal(),)}))
        live = previous_only.features("A", "B", "EPL", jan5, "2324")
        for column in CORE_COLUMNS + EVENT_COLUMNS:
            self.assertAlmostEqual(features[column], live[column])
        self.assertEqual(live["Pre_RestDelta"], -2)
        self.assertEqual(live["Pre_Cup7Delta"], 1)
        self.assertAlmostEqual(live["Pre_XGCoverage"], 2 / 24)

    def test_shot_join_validates_scores_and_excludes_penalties_from_set_pieces(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "epl_2024_fixtures.csv").write_text(
                "fixture_id,date,home,away,score,home_xg,away_xg,totals_unreliable\n"
                "12,2024-08-24,Arsenal,Chelsea,2-1,1.7,.7,false\n"
                "13,2024-08-25,Chelsea,Arsenal,3-1,1.4,.8,false\n"
                "14,2024-08-26,Arsenal,Chelsea,1-1,3,3,true\n",
                encoding="utf-8",
            )
            (directory / "epl_2024_shots.csv").write_text(
                "fixture_id,shot_id,side,situation,understat_xg\n"
                "12,1,h,FromCorner,.4\n12,2,h,Penalty,.76\n"
                "12,3,a,OpenPlay,.7\n12,3,a,OpenPlay,.7\n",
                encoding="utf-8",
            )
            matches = pd.DataFrame([
                ("2024-08-24", "Arsenal", "Chelsea", 2, 1),
                ("2024-08-25", "Chelsea", "Arsenal", 1, 1),
                ("2024-08-26", "Arsenal", "Chelsea", 1, 1),
            ], columns=["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG"]).assign(League="EPL")
            matches["Date"] = pd.to_datetime(matches["Date"])
            events = load_event_history(matches, directory)
        self.assertEqual(len(events), 1)
        self.assertEqual(next(iter(events.values())), (1.7, .7, .4, 0.))
